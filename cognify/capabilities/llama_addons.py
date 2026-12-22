"""ROUND 24 — 44 addons for the merged code capability, all
llama.cpp-compatible: pure-local logic, no cloud calls, and every
artifact they emit (params, JSON bodies, launch commands, smoke
scripts) is consumed directly by the llama-server toolchain. Mirrors
the C# CodeAddons44.cs byte-for-byte. Registry: LlamaBundle."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def estimate_tokens(text: str) -> int:
    """Chars/4 token estimate, floored at one per non-empty word."""
    if not text:
        return 0
    words = len([w for w in re.split(r"[ \n\t]+", text) if w])
    return max(len(text) // 4, words)


# ---- group 1: prompt / context (8) ---------------------------------------


@dataclass
class Budget:
    fits: bool
    prompt_tokens: int
    suggested_n_predict: int
    verdict: str


class ContextBudget:
    def budget(self, prompt: str, n_ctx: int, n_predict: int = 256) -> Budget:
        est = estimate_tokens(prompt)
        fits = est + n_predict <= n_ctx
        suggest = max(64, min(n_predict, max(0, n_ctx - est)))
        if fits:
            verdict = f"fits — ~{est} prompt + {n_predict} completion ≤ {n_ctx} ctx"
        else:
            verdict = (f"overflow — ~{est} prompt + {n_predict} completion > {n_ctx} ctx; "
                       f"set n_predict ≈ {suggest} or raise --ctx-size")
        return Budget(fits, est, suggest, verdict)


class ChatTemplateShaper:
    def shape(self, turns: Sequence[Tuple[str, str]], template: str = "llama3") -> str:
        out = []
        for role, content in turns:
            if template == "chatml":
                out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            elif template == "mistral":
                out.append(f"[INST] {content} [/INST]")
            else:
                out.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
        if template == "chatml":
            out.append("<|im_start|>assistant\n")
        elif template == "llama3":
            out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(out)


class SystemPromptBuilder:
    def build(self, role: str, rules: Sequence[str]) -> str:
        joined = " ".join(r if r.endswith(".") else r + "." for r in rules)
        return f"You are {role}. {joined}".strip()


class PromptTrimmer:
    def trim(self, history: Sequence[str], system: str, budget: int) -> List[str]:
        keep = [system]
        used = estimate_tokens(system)
        for item in reversed(list(history)):
            t = estimate_tokens(item)
            if used + t > budget:
                break
            keep.insert(1, item)
            used += t
        return keep


class StopSequenceSet:
    def for_language(self, language: str) -> List[str]:
        if language == "python":
            return ["\n```", "\ndef main(", "\n\n\n"]
        if language == "csharp":
            return ["\n```", "\n// ---", "\n\n\n"]
        return ["\n```", "\n\n\n"]


class TokenEstimator:
    def estimate(self, text: str) -> Tuple[int, str]:
        est = estimate_tokens(text)
        return est, f"~{est} tokens (chars/4 heuristic; llama.cpp /tokenize is the exact source)"


class PromptCacheKey:
    def key_for(self, system: str, task: str) -> str:
        digest = hashlib.sha256((system + "\x00" + task).encode("utf-8")).hexdigest()
        return "kv-" + digest[:16]


class ContextOverflowGuard:
    def guard(self, prompt_tokens: int, completion_ask: int, n_ctx: int) -> Tuple[bool, str]:
        if prompt_tokens + completion_ask <= n_ctx:
            return True, "ok"
        cut = prompt_tokens + completion_ask - n_ctx
        return False, f"blocked — cut {cut} token(s) or raise --ctx-size"


# ---- group 2: sampling (8) -------------------------------------------------


@dataclass
class SamplingPreset:
    temp: float
    top_p: float
    top_k: int
    min_p: float
    note: str


class SamplingProfile:
    def profile(self, mode: str) -> SamplingPreset:
        if mode == "code":
            return SamplingPreset(0.15, 0.9, 20, 0.05, "low temperature: code wants determinism")
        if mode == "chat":
            return SamplingPreset(0.7, 0.95, 40, 0.05, "mid temperature: conversational")
        if mode == "brainstorm":
            return SamplingPreset(1.0, 0.98, 64, 0.05, "high temperature: divergent ideas")
        return SamplingPreset(0.7, 0.95, 40, 0.05, "default mid profile")


class RepeatPenaltyTuner:
    def for_task(self, task_kind: str) -> Tuple[float, str]:
        if task_kind in ("code", "class", "function"):
            return 1.15, "code echoes identifiers; penalty stops loop scaffolds"
        if task_kind == "script":
            return 1.1, "scripts repeat blocks less than classes"
        return 1.05, "prose tolerates mild repetition"


class SeedPicker:
    def deterministic(self, cycle: int) -> int:
        return 424242 + cycle * 7  # same task → same draft


class MaxTokensSetter:
    def for_task(self, task_kind: str) -> Tuple[int, str]:
        if task_kind == "function":
            return 256, "one function fits 256 tokens comfortably"
        if task_kind == "class":
            return 384, "a class with __init__ plus methods"
        if task_kind == "script":
            return 512, "scripts carry main + helpers"
        return 256, "default completion budget"


class MinPTuner:
    def from_temp(self, temperature: float) -> Tuple[float, str]:
        min_p = round(min(0.12, max(0.02, 0.02 + temperature * 0.08)), 3)
        return min_p, "min_p scales with temperature to keep tails sane"


class LogitBiasSpec:
    def spec(self, forbid_fence: bool = True) -> str:
        if forbid_fence:
            return "bias: forbid the ``` token when completing inside an open fence"
        return "bias: none"


class MirostatTuner:
    def for_length(self, target_tokens: int) -> Tuple[int, float, float, str]:
        mirostat = 2 if target_tokens > 1024 else 0
        note = ("mirostat v2 holds perplexity steady on long generations" if mirostat == 2
                else "mirostat off for short generations — plain top-p is fine")
        return mirostat, 4.0, 0.1, note


class StreamingHint:
    def for_n_predict(self, n_predict: int) -> str:
        if n_predict > 512:
            return "stream (SSE) with keep_alive — long generations feel 3× faster"
        return "buffer is fine under 512 tokens"


# ---- group 3: GGUF / model (8) ----------------------------------------------


class GgufQuantAdvisor:
    def advise(self, param_billions: int, ram_gb: int) -> Tuple[str, str]:
        need = param_billions * 0.6 + 1.0
        if ram_gb >= param_billions * 1.1 + 1.5:
            return "Q8_0", f"{ram_gb} GB RAM fits Q8_0 — best quality"
        if ram_gb >= need:
            return "Q4_K_M", f"{ram_gb} GB RAM fits Q4_K_M (~{need:.1f} GB) — the default"
        return "Q2_K", f"tight — {ram_gb} GB RAM needs aggressive quant or offload"


class GgufMetadataSpec:
    def spec(self, name: str, quant: str, ctx: int) -> str:
        return (f"general.name={name}; general.quant={quant}; "
                f"llama.context_length={ctx}; general.type=chat")


class RamBudgetCheck:
    def check(self, param_billions: int, quant: str, ram_gb: int) -> Tuple[float, bool, str]:
        per_param = {"Q8_0": 1.1, "Q5_K_M": 0.75, "Q4_K_M": 0.6}.get(quant, 0.45)
        need = param_billions * per_param + 0.8
        fits = ram_gb >= need
        return (need, fits, f"{quant} {param_billions}B needs ~{need:.1f} GB — "
                            f"{'fits' if fits else 'does not fit'} in {ram_gb} GB")


class GpuLayerPlanner:
    def plan(self, total_layers: int, vram_gb: int, param_billions: int) -> Tuple[int, str]:
        gb_per_layer = param_billions * 0.6 / max(total_layers, 1)
        offload = min(total_layers, int(vram_gb / max(gb_per_layer, 0.01)))
        return (offload, f"offload {offload}/{total_layers} layers ({vram_gb} GB VRAM, "
                         f"~{gb_per_layer:.2f} GB/layer); rest on CPU")


class ThreadPlanner:
    def plan(self, physical_cores: int) -> Tuple[int, str]:
        return max(1, physical_cores), "physical cores beat hyperthreads for llama.cpp matmuls"


class BatchSizeAdvisor:
    def for_prompt(self, prompt_tokens: int) -> Tuple[int, str]:
        if prompt_tokens > 2048:
            return 2048, "long prompt — larger n_batch cuts prefill time"
        return 512, "default n_batch is fine for short prompts"


class ModelRegistryEntry:
    def entry(self, path: str, quant: str, ctx: int) -> str:
        return f"{path} | {quant} | ctx {ctx} | local GGUF"


class ContextWindowValidator:
    KNOWN = (2048, 4096, 8192, 16384, 32768, 131072)

    def validate(self, n_ctx: int, trained_ctx: int) -> Tuple[bool, str]:
        known = "known-good" if n_ctx in self.KNOWN else "unusual"
        if n_ctx <= trained_ctx:
            return True, f"n_ctx {n_ctx} ({known}) ≤ trained {trained_ctx} — safe"
        return False, (f"n_ctx {n_ctx} exceeds trained {trained_ctx} — "
                       "expect degradation (RoPE scaling required)")


# ---- group 4: server ops (10) ------------------------------------------------


class ServerHealthProbe:
    def interpret(self, health_body: str) -> Tuple[bool, str]:
        if (health_body or "").strip().lower() == "ok":
            return True, "llama-server /health says ok"
        return False, f"llama-server not healthy: '{health_body}'"


class EndpointCatalog:
    ENDPOINTS = ("GET /health", "POST /completion", "POST /tokenize", "POST /detokenize",
                 "POST /embedding", "POST /v1/chat/completions", "GET /props")

    def endpoints(self) -> List[str]:
        return list(self.ENDPOINTS)


class CompletionRequestBuilder:
    def build(self, prompt: str, temperature: float, n_predict: int, seed: int = 424242) -> str:
        return json.dumps({"prompt": prompt, "temperature": temperature,
                           "n_predict": n_predict, "seed": seed, "stream": False})


class ChatRequestBuilder:
    def build(self, system: str, user: str, temperature: float = 0.7, n_predict: int = 256) -> str:
        body = {"messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "temperature": temperature, "max_tokens": n_predict}
        return json.dumps(body)


class EmbeddingRequestSpec:
    def spec(self, input_text: str) -> str:
        return json.dumps({"input": input_text})


class LaunchCommandBuilder:
    def build(self, model_path: str, ctx: int, gpu_layers: int, threads: int,
              port: int = 8080) -> str:
        return (f"llama-server -m {model_path} --ctx-size {ctx} "
                f"--n-gpu-layers {gpu_layers} --threads {threads} "
                f"--host 127.0.0.1 --port {port}")


class PortPicker:
    def pick(self, used: Iterable[int]) -> int:
        used = set(used or ())
        return next(p for p in range(8081, 8480) if p not in used)


class StartupFlagReference:
    FLAGS = ("-m <gguf>", "--ctx-size N", "--n-gpu-layers N", "--threads N", "--n-batch N",
             "--parallel N", "--keep-alive", "--host H --port P", "--embedding")

    def flags(self) -> List[str]:
        return list(self.FLAGS)


class KeepAliveTuner:
    def for_usage(self, usage: str) -> Tuple[str, str]:
        if usage == "interactive":
            return "5m", "interactive — keep the model warm five minutes"
        if usage == "service":
            return "-1", "always-on service — never unload"
        return "60", "occasional — unload after 60 s idle"


class ParallelSlotAdvisor:
    def for_users(self, concurrent_users: int) -> Tuple[int, str]:
        return max(1, concurrent_users), "--parallel N splits ctx into N slots"


# ---- group 5: code-agent integration (10) -------------------------------------


class FenceExtractor:
    def extract(self, reply: str) -> Tuple[str, Optional[str]]:
        m = re.search(r"```(\w*)\n(.*?)```", reply or "", re.DOTALL)
        if not m:
            return "", None
        return m.group(2), m.group(1) or None


class CompletionToPatch:
    def patch_note(self, before: str, after: str) -> str:
        b, a = before.count("\n") + 1, after.count("\n") + 1
        sign = "+" if a >= b else ""
        return f"patch: {b} → {a} lines ({sign}{a - b})"


class GreedyModeAdvisor:
    def for_task(self, task_kind: str) -> Tuple[float, int, str]:
        return 0.0, 0, "greedy decode — code completion wants the argmax token"


class CtxReservePolicy:
    def reserve(self, n_ctx: int, task_kind: str) -> Tuple[int, int, str]:
        reserve = 640 if task_kind == "script" else 384
        return (n_ctx - reserve, reserve,
                f"reserve {reserve} tokens for the draft, prompt may use {n_ctx - reserve}")


class HallucinationGate:
    PY_BUILTINS = ("print", "len", "range", "dict", "list", "str", "int", "float",
                   "set", "enumerate", "zip", "sum")

    def gate(self, code: str) -> List[str]:
        notes: List[str] = []
        calls = sorted(set(re.findall(r"\b([a-z_]+)\s*\(", code or "")))
        for call in calls:
            if call not in self.PY_BUILTINS and not re.search(rf"def\s+{call}\b", code or ""):
                notes.append(f"'{call}' is not a known builtin and is not defined in the draft — verify it exists")
        return notes


class RetrySampler:
    def next_attempt(self, attempt: int) -> Tuple[float, int, str]:
        return (min(0.15 + attempt * 0.2, 1.0), 424242 + attempt * 97,
                "resample #%d: temperature up, new seed — verify failure means the draft was stuck" % attempt)


class TokenSpendLedger:
    def __init__(self) -> None:
        self._spend: List[Tuple[int, int, int]] = []

    def record(self, cycle: int, prompt_tokens: int, completion_tokens: int) -> None:
        self._spend.append((cycle, prompt_tokens, completion_tokens))

    @property
    def total(self) -> int:
        return sum(p + c for _, p, c in self._spend)

    def report(self) -> str:
        parts = ", ".join(f"cycle {c}: ~{p}+{n}" for c, p, n in self._spend)
        return f"ledger: {parts} — total ~{self.total}"


class LocalFirstPolicy:
    def route(self, request: str, prompt_tokens: int, n_ctx: int) -> Tuple[bool, str]:
        if prompt_tokens * 2 < n_ctx:
            return True, "stays local — llama.cpp handles it inside the context budget"
        return False, "needs more context than the local model trains on — split the task"


class ModelCardNote:
    def note(self, name: str, quant: str, ctx: int, ram_gb: float) -> str:
        return f"model card: {name} [{quant}], ctx {ctx}, ~{ram_gb:.1f} GB — served by llama-server"


class SmokeTestScript:
    def script(self, port: int = 8080) -> str:
        return (f"curl -s http://127.0.0.1:{port}/health && "
                f"curl -s http://127.0.0.1:{port}/completion -d "
                "'{\"prompt\":\"say ok\",\"n_predict\":4}'")


class LlamaBundle:
    """Every ROUND 24 addon, attached to the AgentBundle as `.llama`."""

    def __init__(self) -> None:
        self.context_budget = ContextBudget()
        self.chat_template_shaper = ChatTemplateShaper()
        self.system_prompt_builder = SystemPromptBuilder()
        self.prompt_trimmer = PromptTrimmer()
        self.stop_sequence_set = StopSequenceSet()
        self.token_estimator = TokenEstimator()
        self.prompt_cache_key = PromptCacheKey()
        self.context_overflow_guard = ContextOverflowGuard()
        self.sampling_profile = SamplingProfile()
        self.repeat_penalty_tuner = RepeatPenaltyTuner()
        self.seed_picker = SeedPicker()
        self.max_tokens_setter = MaxTokensSetter()
        self.min_p_tuner = MinPTuner()
        self.logit_bias_spec = LogitBiasSpec()
        self.mirostat_tuner = MirostatTuner()
        self.streaming_hint = StreamingHint()
        self.gguf_quant_advisor = GgufQuantAdvisor()
        self.gguf_metadata_spec = GgufMetadataSpec()
        self.ram_budget_check = RamBudgetCheck()
        self.gpu_layer_planner = GpuLayerPlanner()
        self.thread_planner = ThreadPlanner()
        self.batch_size_advisor = BatchSizeAdvisor()
        self.model_registry_entry = ModelRegistryEntry()
        self.context_window_validator = ContextWindowValidator()
        self.server_health_probe = ServerHealthProbe()
        self.endpoint_catalog = EndpointCatalog()
        self.completion_request_builder = CompletionRequestBuilder()
        self.chat_request_builder = ChatRequestBuilder()
        self.embedding_request_spec = EmbeddingRequestSpec()
        self.launch_command_builder = LaunchCommandBuilder()
        self.port_picker = PortPicker()
        self.startup_flag_reference = StartupFlagReference()
        self.keep_alive_tuner = KeepAliveTuner()
        self.parallel_slot_advisor = ParallelSlotAdvisor()
        self.fence_extractor = FenceExtractor()
        self.completion_to_patch = CompletionToPatch()
        self.greedy_mode_advisor = GreedyModeAdvisor()
        self.ctx_reserve_policy = CtxReservePolicy()
        self.hallucination_gate = HallucinationGate()
        self.retry_sampler = RetrySampler()
        self.token_spend_ledger = TokenSpendLedger()
        self.local_first_policy = LocalFirstPolicy()
        self.model_card_note = ModelCardNote()
        self.smoke_test_script = SmokeTestScript()

    NAMES = (
        "context_budget", "chat_template_shaper", "system_prompt_builder", "prompt_trimmer",
        "stop_sequence_set", "token_estimator", "prompt_cache_key", "context_overflow_guard",
        "sampling_profile", "repeat_penalty_tuner", "seed_picker", "max_tokens_setter",
        "min_p_tuner", "logit_bias_spec", "mirostat_tuner", "streaming_hint",
        "gguf_quant_advisor", "gguf_metadata_spec", "ram_budget_check", "gpu_layer_planner",
        "thread_planner", "batch_size_advisor", "model_registry_entry", "context_window_validator",
        "server_health_probe", "endpoint_catalog", "completion_request_builder", "chat_request_builder",
        "embedding_request_spec", "launch_command_builder", "port_picker", "startup_flag_reference",
        "keep_alive_tuner", "parallel_slot_advisor", "fence_extractor", "completion_to_patch",
        "greedy_mode_advisor", "ctx_reserve_policy", "hallucination_gate", "retry_sampler",
        "token_spend_ledger", "local_first_policy", "model_card_note", "smoke_test_script",
    )

    @property
    def names(self) -> List[str]:
        return list(self.NAMES)

    def addons(self) -> Dict[str, object]:
        return {name: getattr(self, name) for name in self.NAMES}
