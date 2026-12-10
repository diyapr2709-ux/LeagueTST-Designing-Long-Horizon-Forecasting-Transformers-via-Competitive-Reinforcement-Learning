"""The core protocol leaguetst/rl4/llm/trainer.py (developer B) calls, driven the way that trainer drives it."""

from __future__ import annotations

import math
import re
from dataclasses import replace

import numpy as np
import pytest
from rl4_fixtures import SPACE4, make_table, surrogate

from leaguetst.rl4 import guard as G
from leaguetst.rl4 import objective
from leaguetst.rl4 import tables as T
from leaguetst.rl4.core import Core, StreamingFilter, TableSampler, group_step_advantages, prompt_safe
from leaguetst.rl4.interfaces import StepOutput, Trajectory
from leaguetst.rl4.objective import MAIN_V4, MAIN_V4_LEAGUE
from leaguetst.rl4.toy import ToyPolicy

PRESET = replace(MAIN_V4, reward=replace(MAIN_V4.reward, group_size=3, pick_budgets=(2.0, 4.0)))
LEAGUE = replace(MAIN_V4_LEAGUE, reward=PRESET.reward)
B_ID_SUBSTRINGS = ("etth", "ettm", "illness", "ilinet", "ilitotal", "fluview", "flunet", "covid", "sarscov",
                   "transformeroil", "influenza")


def _b_id_ok(table_id: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", table_id.lower())
    tokens = [re.sub(r"\d+$", "", t) for t in re.split(r"[^a-z0-9]+", table_id.lower()) if t]
    return not any(m in compact for m in B_ID_SUBSTRINGS) and not any(t in ("ili", "ett", "flu") for t in tokens)


@pytest.fixture(scope="module")
def guard():
    return G.HeldOutGuard.default(G.ProvenanceAllowlist())


def _core(guard, preset=PRESET, **kwargs) -> Core:
    sampler = TableSampler([SPACE4], prior=T.SurrogatePrior(seeds=(1, 2), epochs=(10, 30)))
    validation = [surrogate(900 + i) for i in range(2)]
    return Core(sampler, validation, guard, preset, **kwargs)


class Stub:
    """Proposes k feasible configs (none on every third step), as an LLM that sometimes answers nothing."""

    name = "stub"

    def __init__(self, empty_every: int = 3):
        self.empty_every = empty_every

    def step(self, obs, k, rng_seed):
        if self.empty_every and len(obs.history) % self.empty_every == 2:
            return StepOutput([])
        rng = np.random.default_rng(rng_seed)
        seen = {repr(sorted(c.items())) for c, _, _ in obs.history}
        options = [c for c in obs.configs if repr(sorted(c.items())) not in seen]
        picks = rng.choice(len(options), size=min(k, len(options)), replace=False)
        return StepOutput([options[int(i)] for i in picks])


def _drive(core: Core, specs, policies, max_steps: int = 64):
    """trainer._run_searches: lockstep steps until every env is done or max_steps."""
    envs = [core.new_search(t, s, g) for t, s, g in specs]
    steps = [0] * len(envs)
    for step in range(max_steps):
        active = [i for i, e in enumerate(envs) if not e.done]
        if not active:
            break
        for i in active:
            obs = envs[i].observation()
            envs[i].submit(policies[i].step(obs, core.proposals_per_step(obs, 2), 1000 * i + step))
            steps[i] += 1
    return envs, steps


def test_a_plain_update_runs_through_the_protocol(guard):
    core = _core(guard)
    rng = np.random.default_rng(0)
    tables = core.training_tables(4, 0, rng)
    ids = [core.table_id(t) for t in tables]
    assert all(_b_id_ok(i) for i in ids) and len(set(ids)) == 4
    for t, code in zip(tables, ids):
        specs = [(t, 100 + j, 77) for j in range(PRESET.reward.group_size)]
        envs, steps = _drive(core, specs, [Stub() for _ in specs])
        assert all(e.done for e in envs) and max(steps) < 64
        trajectories = core.finish_group(envs)
        assert len(trajectories) == len(envs)
        for traj, env, n in zip(trajectories, envs, steps):
            assert isinstance(traj, Trajectory) and len(traj.step_rewards) == n == len(traj.steps)
            assert traj.table_id == code and env.observation().table_id == code
            assert traj.epochs_charged == env.episode.spent <= env.episode.budget
        advantages = core.advantages(trajectories, objective.MAIN)
        assert [len(a) for a in advantages] == steps


def test_group_seed_is_the_oracle_seed_and_zero_proposals_end_the_search(guard):
    core = _core(guard)
    table = surrogate(930)
    a, b = core.new_search(table, 1, 55), core.new_search(table, 2, 55)
    config = table.space.choices[table.space.ids[3]]
    view = core.view_of(table)
    for env in (a, b):
        env.submit(StepOutput([view.to_view(config)]))
    assert a.observation().history[0][1] == b.observation().history[0][1]
    lazy = core.new_search(table, 3, 56)
    for _ in range(20):
        if lazy.done:
            break
        lazy.submit(StepOutput([]))
    assert lazy.done and len(lazy.steps) == 8
    with pytest.raises(RuntimeError):
        lazy.submit(StepOutput([]))


def test_flat_groups_get_zero_advantages_and_streaming_filter_keeps_the_upper_share(guard):
    core = _core(guard)
    table = surrogate(931)
    envs = [core.new_search(table, j, 9) for j in range(3)]
    for e in envs:
        while not e.done:
            e.submit(StepOutput([]))
    trajectories = core.finish_group(envs)
    assert objective.is_flat([t.terminal_reward for t in trajectories], 1e-9)
    assert all(r == 0.0 for t in trajectories for r in t.step_rewards)
    assert core.advantages(trajectories, objective.MAIN) == [[0.0] * len(t.steps) for t in trajectories]
    filt = StreamingFilter(replace(PRESET.reward, keep_fraction=0.75), window=64, warm=8)
    sds = np.linspace(0.01, 0.2, 40)
    kept = [filt.keep(float(x)) for x in sds]
    assert all(kept[:8]) and np.mean(kept[8:]) > 0.5


def test_anonymised_views_and_prompt_safety(guard):
    core = _core(guard, anonymise_share=1.0)
    table = core.training_tables(2, 0, np.random.default_rng(1))[0]
    env = core.new_search(table, 1, 2)
    obs = env.observation()
    assert obs.anonymised and list(obs.fields) == ["x1", "x2", "x3", "x4"]
    assert core.feasible(obs, obs.configs[0]) and not core.feasible(obs, {"x1": 9, "x2": 0, "x3": 0, "x4": 0})
    unsafe = make_table(T.Space.product({"patch_tst": [1, 2], "b": [0, 1]}),
                        {c: [1.0 + i] for i, c in enumerate(T.Space.product({"patch_tst": [1, 2], "b": [0, 1]}).ids)})
    assert not prompt_safe(unsafe) and prompt_safe(surrogate(5))
    named = _core(guard, anonymise_share=0.0)
    named._assign_view(unsafe, np.random.default_rng(0))
    assert named.view_of(unsafe).anonymised


def test_league_groups_put_every_rival_inside_the_reward(guard):
    core = _core(guard, preset=LEAGUE)
    table = core.training_tables(1, 0, np.random.default_rng(2))[0]
    pool = ["base", "snap0000", "snap0010"]
    chosen = core.select_rivals(pool, 3, table, np.random.default_rng(0))
    assert len(chosen) == 3 and set(chosen) <= set(pool)
    learners, _ = _drive(core, [(table, j, 31) for j in range(3)], [ToyPolicy((4, 4, 4, 4), w=1.0) for _ in range(3)])
    rivals, _ = _drive(core, [(table, 100 + j, 31) for j in range(3)], [Stub(0) for _ in range(3)])
    asked = []

    class Spy:
        def __init__(self, inner):
            self.inner, self.name = inner, inner.name

        def step(self, obs, k, rng_seed):
            asked.append(k)
            return self.inner.step(obs, k, rng_seed)

    for name, kind in core.league.kinds.items():
        if kind == "baseline":
            core.league.members[name] = Spy(core.league.members[name])
    trajectories = core.finish_league_group(learners, rivals, chosen)
    assert asked and set(asked) == {LEAGUE.trainer.classical_proposals_per_step} == {1}
    group = core._groups[id(trajectories[0])]
    assert len(group.rivals) == 3 + LEAGUE.league.classical_rivals
    log = core.league_log[-1]
    assert log["rivals"][:3] == chosen and log["rivals"][3] in LEAGUE.league.baselines
    for env, score in zip(learners, group.own):
        assert score.truth_reads <= {c for c, *_ in env.episode.charges}
    plain = core.advantages(trajectories, objective.MAIN)
    assert [len(a) for a in plain] == [len(t.steps) for t in trajectories]
    with pytest.raises(ValueError):
        _core(guard).finish_league_group(learners, rivals, chosen)


def test_sampler_pairs_twins_and_teacher_episodes(guard):
    sampler = TableSampler([SPACE4], pool=[surrogate(940), surrogate(941)],
                           mixture={"surrogate": 0.5, "relabelled": 0.5}, prior=T.SurrogatePrior(seeds=(1, 1)))
    tables = sampler(6, 3, np.random.default_rng(4))
    assert len(tables) == 6
    for parent, twin in zip(tables[::2], tables[1::2]):
        assert twin.params["pair"] == parent.params["pair"] and twin.provenance.builder == "generator.antithetic"
    guard.check(tables)
    core = _core(guard)
    from leaguetst.rl4.baselines import CategoricalTPE

    trajectory = core.teacher_episode(tables[0], CategoricalTPE(startup=3), 5)
    assert trajectory.steps and len(trajectory.step_rewards) == len(trajectory.steps)
    assert max(len(out.proposals) for _, out in trajectory.steps) <= PRESET.trainer.llm_proposals_per_step == 8
    assert math.isfinite(trajectory.terminal_reward) and _b_id_ok(trajectory.table_id)


def test_held_out_tables_never_leave_the_core(guard):
    from rl4_fixtures import fresh_copy, heldout_like

    class Bad:
        def __call__(self, n, update, rng):
            return [surrogate(950), fresh_copy(heldout_like())]

    core = Core(Bad(), [surrogate(951)], G.HeldOutGuard([G.build_fingerprint("ETTh1_T336", heldout_like())],
                                                         G.ProvenanceAllowlist(builders=G.TRAINING_BUILDERS | {"fixture"})),
                PRESET)
    with pytest.raises(G.HeldOutTableError):
        core.training_tables(2, 0, np.random.default_rng(0))


def test_check_config_refuses_a_trainer_config_unlike_the_preset(guard):
    from leaguetst.rl4.llm.trainer import TrainConfig

    def cfg(preset, **changes):
        arm = "league_v3" if preset.league is not None else "grpo_v3"
        return replace(TrainConfig.from_preset(preset, arm), **changes)

    plain, league = _core(guard), _core(guard, preset=LEAGUE)
    plain.check_config(cfg(PRESET), PRESET.algo)
    league.check_config(cfg(LEAGUE), LEAGUE.algo)
    for bad in (dict(group_size=8), dict(k=1), dict(peak_lr=1e-4), dict(is_cap=None), dict(league=True),
                dict(max_steps=64), dict(draw_rounds=2), dict(train_fraction=0.5), dict(tables_drawn=48),
                dict(updates=100), dict(max_grad_norm=0.5)):
        with pytest.raises(ValueError):
            plain.check_config(cfg(PRESET, **bad))
    for bad in (dict(league_rivals=4), dict(snapshot_every=1), dict(pool_size=4)):
        with pytest.raises(ValueError):
            league.check_config(cfg(LEAGUE, **bad))
    with pytest.raises(ValueError, match="AlgoSpec"):
        plain.check_config(cfg(PRESET), replace(PRESET.algo, kl=0.04))


def _groups(core, n):
    out = []
    for g in range(n):
        table = surrogate(960 + g)
        envs, _ = _drive(core, [(table, j, 70 + g) for j in range(PRESET.reward.group_size)],
                         [Stub(0) for _ in range(PRESET.reward.group_size)])
        out.append(core.finish_group(envs))
    return out


def _fake_group(core, sd, pair=None, mean=0.5):
    """Trajectories of one group whose own returns have SD ``sd``, registered with the core as finish_group would."""
    from leaguetst.rl4.rewards import Group, SearchScore

    n = core.spec.group_size
    returns = mean + sd * (np.arange(n) - (n - 1) / 2) / np.std(np.arange(n)) if sd else np.full(n, mean)
    scores = [SearchScore(float(r), [0.0], [0.0], [frozenset()]) for r in returns]
    trajectories = [Trajectory("tabfake", [(None, StepOutput([]))], float(r), [0.0], 30.0) for r in returns]
    core._groups[id(trajectories[0])] = Group("fake", scores, [], pair)
    return trajectories


def test_the_streaming_filter_keeps_antithetic_twins_together_and_the_cap_counts_pairs(guard):
    core = _core(guard, preset=replace(PRESET, trainer=replace(PRESET.trainer, tables_per_update=4)))
    core.filter.recent.extend(np.linspace(0.1, 0.2, 64))
    draw = [_fake_group(core, 0.30, "p1"), _fake_group(core, 0.01, "p1"),
            _fake_group(core, 0.20, "p2"), _fake_group(core, 0.01, "p2"),
            _fake_group(core, 0.30, "p3"), _fake_group(core, 0.0, "p3"),
            _fake_group(core, 0.40, "p4"), _fake_group(core, 0.40, "p4"),
            _fake_group(core, 0.40)]
    kept = [a is not None for a in core.batch_advantages(draw, objective.MAIN)]
    # p1: one twin below the quantile, pair mean above it: both kept; p2: pair mean below: both dropped although one
    # twin is above; p3: the flat twin is dropped, its partner kept; p4 would make 3 + 2 > 4: dropped whole; the
    # single still fits.
    assert kept == [True, True, False, False, True, False, False, False, True]
    stats = core.update_stats()
    assert (stats["groups"], stats["kept"], stats["flat"]) == (9, 4, 1)
    assert stats["ratio_final_max"] is None or stats["ratio_final_max"] <= PRESET.reward.max_step_ratio + 1e-9


def test_batch_advantages_use_the_registered_rule_and_the_shuffled_arm_permutes_across_tables(guard):
    plain = _core(guard)
    trajectories = _groups(plain, 8)
    got = plain.batch_advantages(trajectories, objective.MAIN)
    assert sum(g is not None for g in got) >= 1
    for g, t in zip(got, trajectories):
        if g is not None:
            group = plain._groups[id(t[0])]
            assert g == group_step_advantages(group, PRESET.reward)[0]
    stats = plain.update_stats()
    assert stats["groups"] == 8 and stats["kept"] == sum(g is not None for g in got)
    assert stats["ratio_final_max"] is not None and stats["ratio_final_max"] <= PRESET.reward.max_step_ratio + 1e-9
    assert 0.0 <= stats["anchor_hit_rate_mean"] <= 1.0
    assert plain.update_stats()["groups"] == 0
    shuffled = _core(guard, preset=replace(PRESET, shuffle_rewards=True))
    mixed_input = _groups(shuffled, 8)
    assert [t.terminal_reward for t in mixed_input[0]] == [t.terminal_reward for t in trajectories[0]]
    mixed = shuffled.batch_advantages(mixed_input, objective.MAIN)
    assert [m is None for m in mixed] != [g is None for g in got] or any(
        not np.allclose(np.concatenate(m), np.concatenate(g)) for m, g in zip(mixed, got) if m and g)
    with pytest.raises(ValueError, match="draw"):
        shuffled.advantages(mixed_input[0], objective.MAIN)


def test_make_core_builds_a_guarded_core_from_a_preset_name():
    from leaguetst.rl4.core import make_core

    core = make_core("MAIN_V4_UNIFORM", validation=2, space={"a": [0, 1, 2], "b": [0, 1, 2], "c": [0, 1]})
    assert core.preset is objective.MAIN_V4_UNIFORM and core.league.spec.rival_mode == "uniform"
    assert len(core.validation_tables()) == 2
    tables = core.training_tables(4, 0, np.random.default_rng(0))
    assert len(tables) == 4 and all(_b_id_ok(core.table_id(t)) for t in tables)
    assert {t.provenance.tier for t in tables} == {"B"}


def test_training_validation_and_v_seeds_are_disjoint(guard):
    from leaguetst.rl4.core import M_SEED_BASE, TRAIN_SEED_LIMIT, V_SEEDS, make_core, surrogate_seed

    core = make_core("MAIN_V4", validation=3, seed=2, space={"a": [0, 1, 2], "b": [0, 1, 2]})
    m = [surrogate_seed(t) for t in core.validation_tables()]
    assert m == [M_SEED_BASE + 2000 + i for i in range(3)]
    assert TRAIN_SEED_LIMIT <= min(m) and max(m) < V_SEEDS.start and len(V_SEEDS) == 100
    sampler = TableSampler([SPACE4], prior=T.SurrogatePrior(seeds=(1, 2), epochs=(10, 30)))
    drawn = [surrogate_seed(t) for u in range(5) for t in sampler(8, u, np.random.default_rng(u))]
    assert drawn and all(s is not None and 0 <= s < TRAIN_SEED_LIMIT for s in drawn)
    for seed in (m[0], V_SEEDS.start, V_SEEDS.stop - 1):
        bad = _core(guard, preset=PRESET)
        bad.sampler = lambda n, update, rng, s=seed: [surrogate(5), surrogate(s)]
        with pytest.raises(ValueError, match="M or V"):
            bad.training_tables(2, 0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        make_core("MAIN_V4", validation=1001)


def test_a_restored_filter_window_makes_the_same_keep_decisions_and_holds_64_means(guard):
    """Critic Addendum 3, item 10: after 9 or more pairs, a core restored from the saved state into a fresh Core makes
    the same keep decisions as the original on the next 20 pairs, and the window holds at most 64 means."""
    rng = np.random.default_rng(7)
    sds = rng.uniform(0.01, 0.3, size=(200, 2))

    def feed(core, rows, pair0):
        draw = [g for j, (a, b) in enumerate(rows)
                for g in (_fake_group(core, a, f"p{pair0 + j}"), _fake_group(core, b, f"p{pair0 + j}"))]
        return [x is not None for x in core.batch_advantages(draw, objective.MAIN)]

    first = _core(guard)
    for start in range(0, 12, 4):
        feed(first, sds[start:start + 4], start)
    assert len(first.filter.recent) >= 9
    fresh = _core(guard)
    fresh.load_state_dict(first.state_dict())
    for start in range(12, 32, 4):
        assert feed(first, sds[start:start + 4], start) == feed(fresh, sds[start:start + 4], start)
    for start in range(32, 200, 8):
        feed(first, sds[start:start + 8], start)
    assert len(first.filter.recent) == 64 == first.filter.recent.maxlen
    again = _core(guard)
    again.load_state_dict(first.state_dict())
    assert again.filter.recent.maxlen == 64 and list(again.filter.recent) == list(first.filter.recent)


def test_a_table_without_a_reversible_field_is_a_unit_of_one_and_counts_once_toward_the_cap(guard):
    """The critic's note item 2: a sparse table has no antithetic twin, passes the streaming filter as a unit of one
    and counts as one group toward the cap."""
    rng = np.random.default_rng(2)
    records = [{"a": a, "b": b, "v": float(rng.random())} for a in (0, 1) for b in (0, 1, 2) if (a, b) != (1, 2)]
    sparse = T.from_records(records, ("a", "b"), "v", table_id="tierA", dataset="d", source="s", source_sha256="a" * 64,
                            metric="m", metric_split="validation")
    assert T.reversible_fields(sparse.space) == []
    drawn = TableSampler([SPACE4], pool=[sparse], mixture={"pool": 1.0})(6, 0, np.random.default_rng(1))
    assert [t.provenance.builder for t in drawn] == ["converter.from_records"] * 6
    assert all("pair" not in t.params for t in drawn)
    core = _core(guard, preset=replace(PRESET, trainer=replace(PRESET.trainer, tables_per_update=3)))
    core.filter.recent.extend(np.linspace(0.1, 0.2, 64))
    before = len(core.filter.recent)
    kept = [a is not None for a in core.batch_advantages([_fake_group(core, 0.4) for _ in range(4)], objective.MAIN)]
    assert kept == [True, True, True, False]
    assert len(core.filter.recent) == min(64, before + 4) and list(core.filter.recent)[-4:] == pytest.approx([0.4] * 4)


def test_a_pool_table_drawn_twice_as_it_is_gives_two_units_and_is_never_written_to(guard):
    """A pool table is shared by every draw: drawn twice as it is in one draw, each draw is its own per-draw copy
    with its own pair id (and view), the shared table keeps its params, and the two pairs are filtered as two units."""
    base = surrogate(977)
    shared = make_table(base.space, {c: list(base.values(c)) for c in base.space.ids}, table_id="pool_tab")
    before = dict(shared.params)
    drawn = TableSampler([SPACE4], pool=[shared], mixture={"pool": 1.0})(4, 7, np.random.default_rng(1))
    assert shared.params == before and "pair" not in shared.params
    assert [t.provenance.builder for t in drawn] == ["fixture", "generator.antithetic"] * 2
    assert all(t is not shared for t in drawn) and drawn[0] is not drawn[2]
    pairs = [t.params["pair"] for t in drawn]
    assert pairs[0] == pairs[1] and pairs[2] == pairs[3] and pairs[0] != pairs[2]
    core = _core(guard, preset=replace(PRESET, trainer=replace(PRESET.trainer, tables_per_update=2)))
    core.filter.recent.extend(np.linspace(0.1, 0.2, 64))
    kept = [a is not None for a in core.batch_advantages([_fake_group(core, 0.4, pair) for pair in pairs],
                                                        objective.MAIN)]
    # two units of two: the first fills the cap of 2 and the second is dropped whole; one shared id would have made
    # a unit of four, dropped whole
    assert kept == [True, True, False, False]
    sparse_records = [{"a": a, "b": b, "v": float(v)} for (a, b), v in zip(
        [(a, b) for a in (0, 1) for b in (0, 1, 2) if (a, b) != (1, 2)], np.linspace(0.1, 0.5, 5))]
    sparse = T.from_records(sparse_records, ("a", "b"), "v", table_id="sparse", dataset="d", source="s",
                            source_sha256="a" * 64, metric="m", metric_split="validation")
    twice = TableSampler([SPACE4], pool=[sparse], mixture={"pool": 1.0})(2, 0, np.random.default_rng(2))
    assert twice[0] is not twice[1] and all("pair" not in t.params for t in twice) and "pair" not in sparse.params
