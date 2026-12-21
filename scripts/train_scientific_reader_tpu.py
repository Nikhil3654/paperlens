"""PaperLens Qwen3-4B reader. Standalone Kaggle JAX training and paired evaluation."""

import hashlib
import inspect
import json
import math
import os
import re
import string
import time
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from tokenizers import Tokenizer

MODEL = "Qwen/Qwen3-4B"
REV = "1cfa9a7208912126459214e8b04321603b3df60c"
QASPER = "91bc63e221475d59a6e17e4299fbfc5a919d7c7a"
BENCH = {
    "benchmark.jsonl": "c9d365e18f743e050694d877775812d065d8f29b327ed456be0c294950a09325",
    "references.jsonl": "64085f01ff68fff323604e5d0e44dd4bf038daf50b53144204b8db8dceb8dc61",
}
TRAIN_FILES = ("manifest.json", "train.jsonl", "validation.jsonl")
SEED = 42
RANK = 16
ALPHA = 32
LR = 1e-4
EPOCHS = 3
EOS = 151645
PAD = 151643
MAX_NEW = 256
TRAIN_WIDTHS = (1024, 2048, 3072)
EVAL_WIDTHS = (2048, 4608)
ANSWER_WIDTH = 400
BF = jnp.bfloat16


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bundle(root, required, override=None):
    """Read only expected members. Accept a Kaggle mount with a wrapper folder or any ZIP name."""
    base = Path(override or root)
    if not base.exists():
        raise FileNotFoundError(base)
    matches = {}
    first = next(iter(required))

    def add(path, read):
        if first == "manifest.json":
            meta = json.loads(read(first))
            if "reader_splits" not in meta or meta.get("smoke_run"):
                return
        data = {n: read(n) for n in required}
        matches[tuple(digest(b) for b in data.values())] = (str(path), data)

    if base.is_dir():
        for p in base.rglob(first):
            if all((p.parent / n).is_file() for n in required):
                add(p.parent, lambda n, folder=p.parent: (folder / n).read_bytes())
    archives = [base] if base.is_file() else base.rglob("*.zip")
    for path in archives:
        if not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            for member in names:
                if member.split("/")[-1] != first:
                    continue
                prefix = member[: -len(first)]
                if all(prefix + n in names for n in required):
                    add(
                        path, lambda n, archive=z, start=prefix: archive.read(start + n)
                    )
    if len(matches) != 1:
        raise ValueError(
            f"Need one bundle containing {list(required)} under {base}. Matches {[v[0] for v in matches.values()]}. Attach the private input or set the corresponding path in Settings."
        )
    name, files = next(iter(matches.values()))
    print("Loaded", first, "from", name, flush=True)
    return files


def parse_lines(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def read_inputs(root, training=None, benchmark=None):
    raw = bundle(root, TRAIN_FILES, training)
    dev = bundle(root, BENCH, benchmark)
    m = json.loads(raw["manifest.json"])
    if (
        m.get("dataset") != "allenai/qasper"
        or m.get("source_split") != "train"
        or m.get("revision") != QASPER
        or m.get("selected") != m.get("reader_splits")
        or m.get("prompt") != "type_aware"
        or m.get("smoke_run") is not False
    ):
        raise ValueError(
            "Expected complete PaperLens reader export on the pinned QASPER train revision"
        )
    for n, h in {
        **{name: m["sha256"][name] for name in TRAIN_FILES[1:]},
        **BENCH,
    }.items():
        if digest((raw if n in raw else dev)[n]) != h:
            raise ValueError("Checksum mismatch for " + n)
    splits = m["reader_splits"]
    groups = [
        set(splits["train"]),
        set(splits["validation"]),
        set(m["excluded_papers"]["pilot"]),
        set(m["excluded_papers"]["internal_evaluation"]),
    ]
    if list(map(len, groups)) != [675, 75, 50, 88] or len(set.union(*groups)) != 888:
        raise ValueError("Invalid or overlapping paper splits")
    prompts = parse_lines(dev["benchmark.jsonl"])
    if (
        len(prompts) != 253
        or {r["paper_id"] for r in prompts} != groups[3]
        or len({r["question_id"] for r in prompts}) != 253
    ):
        raise ValueError("Expected the frozen 88-paper benchmark")
    seen = set()
    data = {}
    for key, allowed in zip(("train", "validation"), groups):
        rows = parse_lines(raw[key + ".jsonl"])
        if len(rows) != m["statistics"][key]["examples"] or not rows:
            raise ValueError("Incomplete split " + key)
        for r in rows:
            if r["paper_id"] not in allowed or r["example_id"] in seen:
                raise ValueError("Bad or duplicate example " + r["example_id"])
            seen.add(r["example_id"])
            if (
                [msg["role"] for msg in r["messages"]]
                != ["system", "user", "assistant"]
                or not r["answer"].strip()
                or r["messages"][2]["content"] != r["answer"]
            ):
                raise ValueError("Invalid supervision " + r["example_id"])
        data[key] = rows
    print(
        "Paper counts",
        list(map(len, groups)),
        "| Examples",
        len(data["train"]),
        len(data["validation"]),
        len(prompts),
    )
    return (
        data,
        prompts,
        dev["references.jsonl"],
        {**m["sha256"], "manifest.json": digest(raw["manifest.json"])},
    )


def prompt_text(messages):
    # Exact non-thinking Qwen3 two-message chat template. Never stringify an entire dataset row.
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected system and user messages only")
    return (
        "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        )
        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def tokenize_data(data, prompts, tokenizer):
    result = {}
    for key, rows in {**data, "benchmark": prompts}.items():
        dev = key == "benchmark"
        texts = [prompt_text(r["messages"] if dev else r["messages"][:2]) for r in rows]
        prefixes = tokenizer.encode_batch(texts, add_special_tokens=False)
        answers = (
            None
            if dev
            else tokenizer.encode_batch(
                [r["answer"] for r in rows], add_special_tokens=False
            )
        )
        result[key] = []
        for i, p in enumerate(prefixes):
            y = [] if dev else answers[i].ids + [EOS]
            n = len(p.ids) + len(y)
            limits = EVAL_WIDTHS if dev else TRAIN_WIDTHS
            if n > limits[-1] or len(y) > ANSWER_WIDTH:
                raise ValueError(
                    f"{key} row {i} requires {n} tokens, target {len(y)}. Increase the budgets before training."
                )
            result[key].append((next(b for b in limits if n <= b), p.ids, y, i))
        print(
            key,
            "bucket sizes",
            dict(Counter(t[0] for t in result[key])),
            "longest",
            max(len(p) + len(y) for _, p, y, _ in result[key]),
            flush=True,
        )
    return result


def batches(rows, size, epoch=None):
    rng = np.random.default_rng(SEED + (epoch or 0))
    by_width = defaultdict(list)
    for r in rows:
        by_width[r[0]].append(r)
    plan = []
    for width, group in sorted(by_width.items()):
        if epoch is not None:
            rng.shuffle(group)
        plan.extend(group[i : i + size] for i in range(0, len(group), size))
    if epoch is not None:
        rng.shuffle(plan)
    return plan


def collate(rows, size):
    ids = np.full((size, rows[0][0]), PAD, np.int32)
    starts = np.ones(size, np.int32)
    target = np.zeros((size, ANSWER_WIDTH), np.int32)
    counts = np.zeros(size, np.int32)
    for i, (_, p, y, _) in enumerate(rows):
        ids[i, : len(p) + len(y)] = p + y
        starts[i] = len(p)
        target[i, : len(y)] = y
        counts[i] = len(y)
    return ids, starts, target, counts


# --- Qwen3 and LoRA ---
def model_files(local=None, weights=False):
    if local:
        return Path(local)
    from huggingface_hub import snapshot_download

    patterns = ["config.json", "tokenizer.json", "model.safetensors.index.json"]
    if weights:
        patterns += ["model-*.safetensors"]
    return Path(
        snapshot_download(
            MODEL,
            revision=REV,
            allow_patterns=patterns,
            max_workers=2,
            cache_dir="/tmp/paperlens-hf",
        )
    )


def tokenizer_and_config(folder):
    config = json.loads((folder / "config.json").read_text())
    required = dict(
        model_type="qwen3",
        hidden_size=2560,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=9728,
        rope_theta=1000000,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        attention_bias=False,
        hidden_act="silu",
        vocab_size=151936,
        use_sliding_window=False,
        rope_scaling=None,
    )
    if any(config[k] != v for k, v in required.items()):
        raise ValueError("Wrong Qwen3 checkpoint architecture")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if (
        tokenizer.token_to_id("<|im_end|>") != EOS
        or tokenizer.token_to_id("<|endoftext|>") != PAD
    ):
        raise ValueError("Unexpected tokenizer")
    return tokenizer, config


PROJECTIONS = dict(
    q="self_attn.q_proj",
    k="self_attn.k_proj",
    v="self_attn.v_proj",
    o="self_attn.o_proj",
    qn="self_attn.q_norm",
    kn="self_attn.k_norm",
    pre="input_layernorm",
    mid="post_attention_layernorm",
    gate="mlp.gate_proj",
    up="mlp.up_proj",
    down="mlp.down_proj",
)


def load_base(folder, config, replica):
    from safetensors import safe_open

    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with ExitStack() as stack:
        shards = {
            f: stack.enter_context(safe_open(str(folder / f), framework="np"))
            for f in set(index.values())
        }

        def get(key):
            val = shards[index[key]].get_tensor(key)
            if val.dtype.name != "bfloat16":
                raise ValueError("Expected unquantized BF16 weights")
            return val

        def put(a):
            return jax.device_put(a, replica).block_until_ready()

        params = {
            "embed": put(get("model.embed_tokens.weight")),
            "norm": put(get("model.norm.weight")),
            "layers": {},
        }
        layers = config["num_hidden_layers"]
        for name, key in PROJECTIONS.items():
            # Stage one projection at a time so all layers can share one compiled block.
            params["layers"][name] = put(
                np.stack([get(f"model.layers.{i}.{key}.weight") for i in range(layers)])
            )
            print("Loaded", key, params["layers"][name].shape, flush=True)
    return params


def init_lora(config, rank=RANK):
    rng = np.random.default_rng(SEED)
    l = config["num_hidden_layers"]
    h = config["hidden_size"]
    params = {}
    for name, heads in [("q", "num_attention_heads"), ("v", "num_key_value_heads")]:
        out = config[heads] * config["head_dim"]
        params[name + "a"] = rng.normal(0, h ** (-0.5), (l, h, rank)).astype(np.float32)
        params[name + "b"] = np.zeros((l, rank, out), np.float32)
    return params


def rms(x, w):
    f = x.astype(jnp.float32)
    return (f * jax.lax.rsqrt(jnp.mean(f * f, axis=-1, keepdims=True) + 1e-6)).astype(
        x.dtype
    ) * w


def rotary(x, position):
    d = x.shape[-1]
    angle = position[:, :, None, None] * (
        1e6 ** (-jnp.arange(0, d, 2, dtype=jnp.float32) / d)
    )
    a, b = jnp.split(x, 2, axis=-1)
    c, s = jnp.cos(angle).astype(x.dtype), jnp.sin(angle).astype(x.dtype)
    return jnp.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def attend(q, k, v, mask=None):
    dot = jax.nn.dot_product_attention
    if mask is not None:
        return dot(q, k, v, mask=mask, implementation="xla")
    n = q.shape[1]
    if n <= 1024:
        return dot(q, k, v, is_causal=True, implementation="xla")
    # Limit attention scratch space on long sequences without changing causal visibility.
    block = 256

    def piece(i):
        qi = jax.lax.dynamic_slice_in_dim(q, i * block, block, axis=1)
        visible = jnp.arange(n)[None, :] <= (i * block + jnp.arange(block))[:, None]
        return dot(qi, k, v, mask=visible[None, None, :, :], implementation="xla")

    parts = jax.lax.map(jax.checkpoint(piece), jnp.arange(n // block))
    return parts.swapaxes(0, 1).reshape(q.shape)


def forward(
    base, adapters, ids, position, *, cache=None, slot=None, mask=None, save=False
):
    # Inputs are right padded. Training and prefill use causal attention, so later
    # padding never changes valid tokens. Decoding masks cached padding explicitly.
    x = base["embed"][ids]

    def layer(x, parts):
        w, a = parts[:2]
        z = rms(x, w["pre"])

        def project(key):
            y = z @ w[key].T
            if key in ("q", "v"):
                change = (z @ a[key + "a"].astype(z.dtype)) @ a[key + "b"].astype(
                    z.dtype
                )
                y = y + change * (ALPHA / RANK)
            return y.reshape(*z.shape[:2], -1, w["qn"].size)

        q = rotary(rms(project("q"), w["qn"]), position)
        k = rotary(rms(project("k"), w["kn"]), position)
        v = project("v")
        if cache is not None:
            k = jax.lax.dynamic_update_slice_in_dim(parts[2][0], k, slot, axis=1)
            v = jax.lax.dynamic_update_slice_in_dim(parts[2][1], v, slot, axis=1)
        y = attend(q, k, v, mask).reshape(*x.shape[:2], -1)
        x = x + y @ w["o"].T
        z = rms(x, w["mid"])
        x = x + (jax.nn.silu(z @ w["gate"].T) * (z @ w["up"].T)) @ w["down"].T
        return x, (k, v) if save else None

    stack = (
        (base["layers"], adapters)
        if cache is None
        else (base["layers"], adapters, cache)
    )
    x, kv = jax.lax.scan(
        layer if save else jax.checkpoint(layer, prevent_cse=False), x, stack
    )
    return rms(x, base["norm"]), kv


def loss_sum(a, base, batch):
    ids, start, targets, count = batch
    hidden, _ = forward(base, a, ids, jnp.arange(ids.shape[1])[None, :])
    steps = jnp.arange(targets.shape[1])[None, :]
    # Position prefix_length - 1 predicts the first assistant token. Only real
    # completion tokens, including EOS, contribute to each example's loss.
    pos = jnp.minimum(start[:, None] - 1 + steps, ids.shape[1] - 1)
    tail = hidden[jnp.arange(ids.shape[0])[:, None], pos]
    logits = (tail @ base["embed"].T).astype(jnp.float32)
    gold = jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    nll = jax.nn.logsumexp(logits, axis=-1) - gold
    per_example = jnp.where(steps < count[:, None], nll, 0).sum(-1) / jnp.maximum(
        count, 1
    )
    return per_example.sum()


def generate(base, a, ids, lengths, limit=MAX_NEW, eos=EOS, pad=PAD):
    n, width = ids.shape
    hidden, kv = forward(base, a, ids, jnp.arange(width)[None, :], save=True)

    def predict(h):
        return jnp.argmax(h @ base["embed"].T, axis=-1).astype(jnp.int32)

    def ended(token):
        return (token == eos) | (token == pad)

    first = predict(hidden[jnp.arange(n), lengths - 1])
    out = jnp.full((n, limit), pad, jnp.int32).at[:, 0].set(first)
    kv = tuple(jnp.pad(t, ((0, 0), (0, 0), (0, limit), (0, 0), (0, 0))) for t in kv)
    cols = jnp.arange(width + limit)[None, :]

    def cond(state):
        i, _, _, _, done = state
        return (i < limit - 1) & ~jnp.all(done)

    def step(state):
        i, kv, out, last, done = state
        visible = (cols < lengths[:, None]) | ((cols >= width) & (cols <= width + i))
        h, kv = forward(
            base,
            a,
            last[:, None],
            lengths[:, None] + i,
            cache=kv,
            slot=width + i,
            mask=visible[:, None, None, :],
            save=True,
        )
        token = jnp.where(done, pad, predict(h[:, 0]))
        return i + 1, kv, out.at[:, i + 1].set(token), token, done | ended(token)

    return jax.lax.while_loop(cond, step, (0, kv, out, first, ended(first)))[2]


# --- Distributed updates ---
def distributed(devices):
    mesh = Mesh(np.array(devices), ("data",))
    replicated = NamedSharding(mesh, P())
    batch_axis = NamedSharding(mesh, P("data"))

    def total(x):
        return jax.lax.psum(x, "data")

    def train(base, state, batch, rate, step):
        a, m, v = state
        cost, g = jax.value_and_grad(loss_sum)(a, base, batch)
        count = total((batch[-1] > 0).sum())
        g = jax.tree.map(lambda x: total(x) / count, g)
        norm = jnp.sqrt(sum(jnp.sum(t * t) for t in jax.tree.leaves(g)))
        g = jax.tree.map(lambda x: x / jnp.maximum(norm, 1.0), g)
        m = jax.tree.map(lambda p, x: 0.9 * p + 0.1 * x, m, g)
        v = jax.tree.map(lambda p, x: 0.999 * p + 0.001 * x * x, v, g)

        def update(x, u, s):
            return x - rate * (
                (u / (1 - 0.9**step)) / (jnp.sqrt(s / (1 - 0.999**step)) + 1e-8)
                + 0.01 * x
            )

        a = jax.tree.map(update, a, m, v)
        return (a, m, v), total(cost) / count, norm

    def validate(base, a, batch):
        return total(loss_sum(a, base, batch))

    def compile_sharded(fn, inputs, outputs):
        if hasattr(jax, "shard_map"):
            shard_map = jax.shard_map
        else:
            from jax.experimental.shard_map import shard_map
        params = inspect.signature(shard_map).parameters
        check = {"check_vma": False} if "check_vma" in params else {"check_rep": False}
        mapped = shard_map(fn, mesh=mesh, in_specs=inputs, out_specs=outputs, **check)
        return jax.jit(mapped)

    update = compile_sharded(train, (P(), P(), P("data"), P(), P()), P())
    evaluate = compile_sharded(validate, (P(), P(), P("data")), P())
    decode = compile_sharded(
        lambda b, a, x, l: generate(b, a, x, l),
        (P(), P(), P("data"), P("data")),
        P("data"),
    )
    return replicated, batch_axis, update, evaluate, decode


def schedule(step, total):
    warm = max(1, round(total * 0.05))
    t = max(step - warm, 0) / max(1, total - warm)
    return np.float32(LR * min(1, step / warm) * (0.55 + 0.45 * math.cos(math.pi * t)))


def write_bytes(path, raw):
    temp = path.with_suffix(".partial")
    temp.write_bytes(raw)
    os.replace(temp, path)


def record(path, data):
    write_bytes(path, json.dumps(data, indent=2, allow_nan=False).encode())


def checkpoint(out, state, best, meta):
    # One atomic archive ties model, optimizer moments, shuffle cursor and best to the same step.
    path = out / "reader_checkpoint.npz"
    temp = out / "reader_pending.tmp"
    values = {
        f"{i}_{k}": np.asarray(v)
        for i, part in enumerate((*state, best))
        for k, v in part.items()
    }
    if not all(np.isfinite(arr).all() for arr in values.values()):
        raise FloatingPointError("Invalid checkpoint. Previous save retained.")
    with temp.open("wb") as f:
        np.savez(f, **values, info=np.asarray(json.dumps(meta, allow_nan=False)))
    os.replace(temp, path)
    record(out / "progress.json", meta)


def restore(path, initial, signature):
    with np.load(path, allow_pickle=False) as ck:
        meta = json.loads(ck["info"].item())
        if meta["signature"] != signature:
            raise ValueError(
                "Incompatible checkpoint. Check the TPU count, dataset, settings and code version."
            )
        parts = [{k: ck[f"{i}_{k}"] for k in initial} for i in range(4)]
        for p in parts:
            if any(
                v.shape != initial[k].shape
                or v.dtype != np.float32
                or not np.isfinite(v).all()
                for k, v in p.items()
            ):
                raise ValueError("Invalid adapter or optimizer state")
    return tuple(parts[:3]), parts[3], meta


def export_peft(out, a, meta):
    from safetensors.numpy import save

    tensors = {}
    for i in range(a["qa"].shape[0]):
        for key in ("q", "v"):
            for side in ("a", "b"):
                name = f"base_model.model.model.layers.{i}.self_attn.{key}_proj.lora_{side.upper()}.weight"
                tensors[name] = np.ascontiguousarray(np.asarray(a[key + side])[i].T)
    config = dict(
        base_model_name_or_path=MODEL,
        revision=REV,
        peft_type="LORA",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
        r=RANK,
        lora_alpha=ALPHA,
        lora_dropout=0.0,
        bias="none",
        inference_mode=True,
    )
    tmp = out / "adapter.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("adapter_config.json", json.dumps(config, indent=2))
        z.writestr(
            "adapter_model.safetensors", save(tensors, metadata={"format": "pt"})
        )
        z.writestr("selection.json", json.dumps(meta, indent=2))
    os.replace(tmp, out / "reader_adapter.zip")


def train_reader(
    base,
    initial,
    encoded,
    ops,
    size,
    out,
    sig,
    resume,
    mode,
    epoch_limit,
    save_every,
    max_minutes=0,
):
    rep, shard, update, evaluate, _ = ops
    per_epoch = len(batches(encoded["train"], size))
    total = EPOCHS * per_epoch
    cp = out / "reader_checkpoint.npz"
    if cp.exists() or resume:
        path = cp if cp.exists() else Path(resume)
        state, best, meta = restore(path, initial, sig)
        print("Resuming from", path, "step", meta["step"], flush=True)
    else:
        zeros = jax.tree.map(np.zeros_like, initial)
        state = (initial, zeros, zeros)
        best = initial
        meta = dict(
            signature=sig,
            step=0,
            epochs=[],
            best_epoch=None,
            best_loss=None,
            running_nll=0.0,
            running_n=0,
            steps_per_epoch=per_epoch,
            total_steps=total,
        )
    epoch0 = len(meta["epochs"])
    if not (
        0 <= epoch0 <= EPOCHS
        and epoch0 * per_epoch <= meta["step"] <= min(total, (epoch0 + 1) * per_epoch)
    ):
        raise ValueError("Checkpoint cursor mismatch")
    if mode == "evaluate" and epoch0 != EPOCHS:
        raise ValueError("Evaluation needs the completed training checkpoint")
    if epoch0 == EPOCHS:
        if not cp.exists() or not (out / "progress.json").exists():
            checkpoint(out, state, best, meta)
        export_peft(out, best, meta)
        return best, meta
    state = jax.device_put(state, rep)
    started = time.monotonic()
    start_step = meta["step"]
    stop = min(EPOCHS, epoch0 + epoch_limit)
    print(
        per_epoch,
        "steps per epoch |",
        total,
        "total | compiling each sequence width on first use",
        flush=True,
    )
    for epoch in range(epoch0, stop):
        plan = batches(encoded["train"], size, epoch)
        for rows in plan[meta["step"] - epoch * per_epoch :]:
            batch = jax.device_put(collate(rows, size), shard)
            step = meta["step"] + 1
            step_started = time.monotonic()
            state, cost, norm = update(
                base, state, batch, schedule(step, total), np.int32(step)
            )
            cost, norm = float(cost), float(norm)
            if not math.isfinite(cost + norm) or (step == 1 and norm == 0):
                raise FloatingPointError(
                    f"Invalid update at {step}. Previous checkpoint retained."
                )
            meta["step"] = step
            meta["running_nll"] += cost * len(rows)
            meta["running_n"] += len(rows)
            if step == 1 or step % 20 == 0:
                print(
                    f"step {step}/{total} | loss {cost:.4f} | grad {norm:.4f} | last {time.monotonic() - step_started:.2f}s | {(time.monotonic() - started) / (step - start_step):.2f} s/step incl. compilation",
                    flush=True,
                )
            if step == 1 or step % save_every == 0:
                checkpoint(out, state, best, meta)
            if mode == "smoke":
                if step != 1 or not np.any(np.asarray(state[0]["qb"])):
                    raise ValueError(
                        "Smoke test needs a fresh directory and a real adapter update"
                    )
                restore(cp, initial, sig)
                print(
                    "SMOKE PASSED | updated LoRA weights and reloaded the checkpoint. No benchmark score."
                )
                return None, meta
            if max_minutes and (time.monotonic() - started) / 60 >= max_minutes:
                checkpoint(out, state, best, meta)
                print(
                    "Time budget reached. Checkpoint saved. Continue training in the next session.",
                    flush=True,
                )
                return best, meta
        if meta["running_n"] != len(encoded["train"]):
            raise ValueError("Incomplete epoch")
        valid = sum(
            float(evaluate(base, state[0], jax.device_put(collate(rows, size), shard)))
            for rows in batches(encoded["validation"], size)
        ) / len(encoded["validation"])
        if not math.isfinite(valid):
            raise FloatingPointError("Invalid validation loss")
        metric = dict(
            epoch=epoch + 1,
            training_nll=meta["running_nll"] / meta["running_n"],
            validation_nll=valid,
        )
        meta["epochs"].append(metric)
        meta.update(running_nll=0.0, running_n=0)
        if meta["best_loss"] is None or valid < meta["best_loss"]:
            best = jax.device_get(state[0])
            meta.update(best_epoch=epoch + 1, best_loss=valid)
        checkpoint(out, state, best, meta)
        export_peft(out, best, meta)
        print(metric, "| selected epoch", meta["best_epoch"], flush=True)
    return best, meta


# --- Frozen development benchmark ---
def clean(text):
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return ""
    text = text.strip()
    return "Unanswerable" if re.fullmatch(r"unanswerable[.!]?", text, re.I) else text


def norm(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def f1(prediction, reference):
    p, r = norm(prediction).split(), norm(reference).split()
    common = sum((Counter(p) & Counter(r)).values())
    return 2 * common / (len(p) + len(r)) if common else 0.0


def score(rows, labels):
    refs = {r["question_id"]: r for r in labels}
    if len(refs) != len(labels) or set(refs) != set(rows):
        raise ValueError("Unpaired reference IDs")
    scored = []
    for qid in sorted(rows):
        answer = rows[qid]["answer"]
        gold = refs[qid]["references"]
        types = {r["type"] for r in gold}
        category = next(iter(types)) if len(types) == 1 else "mixed"
        abstain = norm(answer) == "unanswerable"
        scored.append(
            dict(
                question_id=qid,
                paper_id=refs[qid]["paper_id"],
                type=category,
                answer=answer,
                answer_f1=max(f1(answer, r["answer"]) for r in gold),
                exact_match=any(norm(answer) == norm(r["answer"]) for r in gold),
                false_abstention=abstain and "none" not in types,
                missed_abstention=not abstain and types == {"none"},
                determinate="none" not in types or types == {"none"},
                hit_token_limit=rows[qid]["hit_token_limit"],
            )
        )

    def pct(key, values):
        return 100 * sum(r[key] for r in values) / len(values)

    determinate = [r for r in scored if r["determinate"]]
    false = sum(r["false_abstention"] for r in scored)
    missed = sum(r["missed_abstention"] for r in scored)
    stats = dict(
        questions=len(scored),
        answer_f1=pct("answer_f1", scored),
        exact_match=pct("exact_match", scored),
        false_abstentions=false,
        missed_abstentions=missed,
        answerability_accuracy=100 * (1 - (false + missed) / len(determinate))
        if determinate
        else None,
        empty_predictions=sum(not r["answer"] for r in scored),
        token_limit_count=sum(r["hit_token_limit"] for r in scored),
        by_type={},
    )
    for kind in sorted({r["type"] for r in scored}):
        subset = [r for r in scored if r["type"] == kind]
        stats["by_type"][kind] = dict(n=len(subset), answer_f1=pct("answer_f1", subset))
    return stats, scored


def paired(before, after):
    def index(rows):
        return {(r["paper_id"], r["question_id"]): r["answer_f1"] for r in rows}

    a, b = index(before), index(after)
    if a.keys() != b.keys() or len(a) != len(before) or len(b) != len(after) or not a:
        raise ValueError("Expected unique, paired predictions")
    grouped = defaultdict(list)
    for key in sorted(a):
        grouped[key[0]].append(100 * (b[key] - a[key]))
    total = np.array([sum(g) for g in grouped.values()])
    n = np.array([len(g) for g in grouped.values()])
    rng = np.random.default_rng(SEED)
    ix = rng.integers(len(n), size=(4000, len(n)))
    lo, hi = np.quantile(total[ix].sum(1) / n[ix].sum(1), [0.025, 0.975])
    return dict(
        delta_pp=float(total.sum() / n.sum()),
        low_pp=float(lo),
        high_pp=float(hi),
        draws=4000,
        seed=SEED,
        papers=len(n),
    )


def evaluate_reader(
    base,
    initial,
    best,
    meta,
    ops,
    size,
    encoded,
    prompts,
    raw_labels,
    tokenizer,
    out,
    prior=None,
):
    rep, shard, _, _, decode = ops
    path = out / "predictions.json"
    fingerprint = digest(
        json.dumps(meta["signature"], sort_keys=True).encode()
        + b"".join(np.asarray(best[k]).tobytes() for k in sorted(best))
    )
    saved = dict(run=fingerprint, frozen={}, tuned={})
    old = (
        path if path.exists() else (Path(prior).with_name(path.name) if prior else None)
    )
    if old and old.is_file():
        saved = json.loads(old.read_bytes())
        if saved["run"] != fingerprint:
            raise ValueError("Predictions belong to a different run")
    for name, weights in [("frozen", initial), ("tuned", best)]:
        a = jax.device_put(weights, rep)
        predictions = saved[name]
        for rows in batches(encoded["benchmark"], size):
            keys = [prompts[r[-1]]["question_id"] for r in rows]
            if all(k in predictions for k in keys):
                continue
            ids, lengths = collate(rows, size)[:2]
            # Duplicate a real prompt in unused slots to avoid generating for all-padding inputs.
            ids[len(rows) :] = ids[0]
            lengths[len(rows) :] = lengths[0]
            generated = np.asarray(
                decode(
                    base, a, jax.device_put(ids, shard), jax.device_put(lengths, shard)
                )
            )
            for key, tokens in zip(keys, generated):
                cut = next(
                    (i for i, t in enumerate(tokens) if t in (EOS, PAD)), len(tokens)
                )
                text = tokenizer.decode(tokens[:cut].tolist(), skip_special_tokens=True)
                predictions[key] = dict(
                    answer=clean(text), hit_token_limit=cut == len(tokens)
                )
            record(path, saved)
            print(name, len(predictions), "/", len(prompts), flush=True)
    record(path, saved)
    labels = parse_lines(raw_labels)
    report = dict(
        unit="percent",
        split="internal development",
        context="qwen4b80_unique10",
        strategy="type_aware",
        config=meta["signature"],
        selected_epoch=meta["best_epoch"],
        epochs=meta["epochs"],
    )
    details = {}
    for name in ["frozen", "tuned"]:
        report[name], details[name] = score(saved[name], labels)
    report["paired_answer_f1"] = paired(details["frozen"], details["tuned"])
    record(out / "scores.json", details)
    record(out / "summary.json", report)
    tmp = out / "results.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n in [
            "predictions.json",
            "scores.json",
            "summary.json",
            "progress.json",
            "runtime.json",
        ]:
            z.write(out / n, n)
    os.replace(tmp, out / "scientific_reader_tpu_results.zip")
    print(json.dumps(report, indent=2))
    return report


# --- Run settings ---
def run(
    mode="smoke",
    root="/kaggle/input",
    work="/kaggle/working",
    training=None,
    benchmark=None,
    local_model=None,
    resume=None,
    epoch_limit=EPOCHS,
    save_every=50,
    max_minutes=0,
):
    if (
        mode not in ("inspect", "smoke", "train", "evaluate", "all")
        or epoch_limit < 1
        or save_every < 1
        or max_minutes < 0
    ):
        raise ValueError("Invalid run settings")
    data, prompts, labels, hashes = read_inputs(root, training, benchmark)
    if mode != "inspect":
        devices = jax.local_devices()
        if (
            not devices
            or any(d.platform != "tpu" for d in devices)
            or jax.process_count() != 1
        ):
            raise RuntimeError(
                "Select a single-host TPU in Kaggle Settings, restart and rerun. Refusing a CPU or GPU training run."
            )
        size = len(devices)
        print(
            "JAX",
            jax.__version__,
            "|",
            size,
            "TPU devices",
            devices[0].device_kind,
            flush=True,
        )
        for device in devices:
            stats = device.memory_stats() or {}
            if 0 < stats.get("bytes_limit", 0) < 12 * 2**30:
                raise RuntimeError(
                    "This replica needs a TPU with at least 12 GiB per visible device."
                )
    folder = model_files(local_model)
    tokenizer, cfg = tokenizer_and_config(folder)
    encoded = tokenize_data(data, prompts, tokenizer)
    if mode == "inspect":
        print("Inputs and tokenizer passed. No model weights loaded.")
        return
    out = Path(work) / ("reader_smoke" if mode == "smoke" else "reader_tpu")
    out.mkdir(parents=True, exist_ok=True)
    if mode == "smoke" and (out / "reader_checkpoint.npz").exists():
        print(
            "Existing smoke checkpoint found. Use a fresh output folder for another test."
        )
        return
    if mode == "smoke":
        resume = None
    if resume == "auto":
        choices = list(Path(root).rglob("reader_checkpoint.npz"))
        choices = [p for p in choices if "reader_smoke" not in p.parts]
        if len(choices) > 1:
            raise ValueError(f"Choose one RESUME file from {choices}")
        resume = choices[0] if choices else None
    cp = out / "reader_checkpoint.npz"
    if resume and not Path(resume).is_file():
        raise FileNotFoundError(resume)
    if mode == "evaluate" and not (cp.exists() or resume):
        raise ValueError("Attach the completed reader_checkpoint.npz and set RESUME")
    init = init_lora(cfg)
    sig = dict(
        version=1,
        implementation=digest(Path(__file__).read_bytes()),
        answer_width=ANSWER_WIDTH,
        evaluation_widths=list(EVAL_WIDTHS),
        model=MODEL,
        revision=REV,
        tokenizer=digest((folder / "tokenizer.json").read_bytes()),
        data=hashes,
        benchmark=BENCH,
        devices=size,
        training_widths=list(TRAIN_WIDTHS),
        rank=RANK,
        alpha=ALPHA,
        lr=LR,
        epochs=EPOCHS,
        seed=SEED,
        max_new_tokens=MAX_NEW,
        smoke=mode == "smoke",
    )
    if resume or cp.exists():
        _, _, before = restore(cp if cp.exists() else Path(resume), init, sig)
        if mode == "evaluate" and len(before["epochs"]) != EPOCHS:
            raise ValueError("Complete the remaining training epochs before evaluating")
    record(
        out / "runtime.json",
        dict(
            jax=jax.__version__,
            device=str(devices[0].device_kind),
            precision="bfloat16",
            devices=size,
            mode=mode,
            trainable=sum(v.size for v in init.values()),
            config=sig,
        ),
    )
    print(
        "Trainable adapter parameters", sum(v.size for v in init.values()), flush=True
    )
    ops = distributed(devices)
    base = load_base(model_files(local_model, True), cfg, ops[0])
    best, meta = train_reader(
        base,
        init,
        encoded,
        ops,
        size,
        out,
        sig,
        resume,
        mode,
        epoch_limit,
        save_every,
        max_minutes,
    )
    if mode in ("all", "evaluate") and len(meta["epochs"]) == EPOCHS:
        return evaluate_reader(
            base,
            init,
            best,
            meta,
            ops,
            size,
            encoded,
            prompts,
            labels,
            tokenizer,
            out,
            resume,
        )
    print("Saved under", out)
    if mode != "smoke":
        print(
            "Completed epochs",
            len(meta["epochs"]),
            "of",
            EPOCHS,
            "| preserve reader_checkpoint.npz before ending the session",
        )
    return meta


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=["inspect", "smoke", "train", "all", "evaluate"],
        default="smoke",
    )
    for field in ("root", "work", "training", "benchmark", "local_model", "resume"):
        p.add_argument("--" + field.replace("_", "-"), default=argparse.SUPPRESS)
    p.add_argument("--epoch-limit", type=int, default=EPOCHS)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--max-minutes", type=int, default=0)
    run(**vars(p.parse_args()))
