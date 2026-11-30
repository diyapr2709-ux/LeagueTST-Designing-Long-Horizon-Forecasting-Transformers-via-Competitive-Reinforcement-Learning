"""E4b version 2 end to end on the CPU with a tiny random Qwen2 model and the real Qwen tokenizer.

Runs the GRPO loop (relabelled episodes, unseen decoding, rivals in the
reward, on-policy check, KL, LoRA update, adapter save) and a deployment of
the saved adapter, so no shape or masking error reaches the cluster. Skipped
when the pinned tokenizer is not in the local Hugging Face cache (no download
in tests).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from leaguetst.architect.runner import MODEL, REVISION
from leaguetst.search import configs_by_id

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")


@pytest.fixture(scope="module")
def tok():
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    except Exception:  # not cached on this machine
        pytest.skip("pinned Qwen tokenizer not in the local cache")
    tokenizer.padding_side = "left"
    return tokenizer


def tiny_model(tok):
    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                                      tie_word_embeddings=True)
    return transformers.Qwen2ForCausalLM(config).eval()


@pytest.fixture(scope="module")
def rows():
    rng = np.random.default_rng(0)
    out = []
    for cid, config in configs_by_id().items():
        quality = 0.2 + 0.02 * config.n_layers + 0.03 * config.instance_norm + rng.normal(0, 0.01)
        for seed in (1, 2, 3):
            n = int(rng.integers(8, 31))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.005, n))
            out.append({"config_id": cid, "seed": seed, "val_curve": curve, "train_curve": [v * 0.8 for v in curve],
                        "best_val_mse": min(curve), "epochs_run": n, "model_config": config.to_dict()})
    return out


def test_train_and_deploy_on_cpu(tok, rows, tmp_path):
    from leaguetst.architect import llm2

    job = {"seed": 100, "device": "cpu", "rows": rows, "dataset": "ILI", "horizon": 24, "steps": 4,
           "episode_budget": 150, "lr": 1e-3, "beta": 0.04, "group": 4, "n_rivals": 2, "rivals": "strength",
           "relabel": True, "noise_sd": 0.0, "out_dir": str(tmp_path / "policy"), "model": MODEL, "revision": REVISION}
    record = llm2.train(job, loaded=(tok, tiny_model(tok)))
    log = record["log"]
    assert log and (tmp_path / "policy" / "adapter" / "adapter_config.json").exists()
    assert record["episodes"] >= 2  # 150 epochs end an episode within four steps
    seen_by_episode: dict[int, set] = {}
    for row in log:
        seen = seen_by_episode.setdefault(row["episode"], set())
        ids = [c for c, _ in row["proposals"]]
        assert row["invalid"] == 0 and all(c is not None and c not in seen for c in ids)
        seen.update(ids)
        assert row["onpolicy_mean"] <= llm2.ON_POLICY_LIMIT and row["kl"] >= 0.0 and row["entropy"] > 0.0
        assert np.isclose(sum(row["advantages"]), 0.0, atol=1e-5)
        assert set(row["relabelling"]) == {"n_heads", "dropout", "instance_norm", "fixed_architectures"}
        if row["rivals"]:
            assert all(c in seen for c, _ in row["rival_ids"])
    assert any(row["rivals"] > 0 for row in log)
    # N2: the instance-norm map alternates between kept and swapped from one episode to the next.
    swaps = {}
    for row in log:
        swaps[row["episode"]] = row["relabelling"]["instance_norm"]["False"] == "True"
    ordered = [swaps[e] for e in sorted(swaps)]
    assert all(x != y for x, y in zip(ordered, ordered[1:]))
    assert all("rivals_corr" in row for row in log)
    assert all(np.isclose(row["advantage_sd"], np.std(row["advantages"]), atol=1e-5) for row in log)
    # The LoRA weights move: gradients reach them and the policy drifts from the base model after the first update.
    assert all(row["grad_norm"] > 0 for row in log) and max(row["kl"] for row in log[1:]) > 0
    json.dumps(record)  # the record is serialisable as the driver writes it

    search = {"device": "cpu", "rows": rows, "dataset": "ILI", "horizon": 24, "budget": 120, "seeds": [0, 1],
              "method": "grpo_league2_from_ETTh1", "adapter": str(tmp_path / "policy" / "adapter"), "group": 4,
              "noise_sd": 0.0, "model": MODEL, "revision": REVISION}
    results = llm2.search(search, loaded=(tok, tiny_model(tok)))
    assert [r["seed"] for r in results] == [0, 1]
    for run in results:
        full = [c[0] for c in run["charges"] if c[3] == "full"]
        assert run["invalid"] == 0 and len(full) == len(set(full)) and run["spent"] <= 120
        assert run["trace"] and run["lookups"] == len(full)
    json.dumps(results)
