# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Estimate seat-stratified independent reference curves at S3's observed completion-token budget."""

import math
import random
from collections import Counter
from itertools import combinations, product

import numpy as np


EXACT_VOTE_MAX = 5000  # Matches the exhaustive enumeration cutoff in RCI's seat-stratified vote.


def _pass_at(k, seats, target):
    base, extras = divmod(k, len(seats))
    # The coefficient at index j sums the probabilities of no correct answer over allocations with j extra seats.
    coefficients = [1.0] + [0.0] * extras
    for seat in seats:
        size = len(seat)
        wrong = sum(answer != target for answer in seat)
        no_hit = math.comb(wrong, base) / math.comb(size, base)
        extra_no_hit = no_hit * max(wrong - base, 0) / (size - base) if extras else 0.0
        for j in range(extras, 0, -1):
            coefficients[j] = coefficients[j] * no_hit + coefficients[j - 1] * extra_no_hit
        coefficients[0] *= no_hit
    return 1.0 - coefficients[extras] / math.comb(len(seats), extras)


def _vote_score(answers, target):
    votes = Counter(answer for answer in answers if answer is not None)
    if not votes[target]:
        return 0.0
    high = max(votes.values())
    return (votes[target] == high) / sum(count == high for count in votes.values())


def _vote_at(k, seats, target, rng, draws):
    if k <= 1:
        return k * _pass_at(1, seats, target)
    base, extras = divmod(k, len(seats))
    size = len(seats[0])  # Every seat has the same number of independent attempts.
    plans = math.comb(len(seats), extras)
    samples_per_plan = math.comb(size, base) ** (len(seats) - extras) * math.comb(size, base + 1) ** extras
    if plans * samples_per_plan <= EXACT_VOTE_MAX:
        score = 0.0
        for extra_seats in combinations(range(len(seats)), extras):
            samples = [combinations(seat, base + (i in extra_seats)) for i, seat in enumerate(seats)]
            score += sum(
                _vote_score((answer for group in sample for answer in group), target) for sample in product(*samples)
            )
        return score / (plans * samples_per_plan)

    score = 0.0
    for _ in range(draws):
        extra_seats = set(rng.sample(range(len(seats)), extras))
        score += _vote_score(
            (answer for i, seat in enumerate(seats) for answer in rng.sample(seat, base + (i in extra_seats))), target
        )
    return score / draws


def _seat_answers(reference):
    return [[tuple(a["answer"]) if a["answer"] is not None else None for a in seat] for seat in reference["seats"]]


def _pass_at_budget(budget, seats, target):
    lo, hi = math.floor(budget), math.ceil(budget)
    low = _pass_at(lo, seats, target)
    return low + (budget - lo) * (_pass_at(hi, seats, target) - low) if hi > lo else low


def ladder_rows(teams, pool, vote_draws):
    if teams.keys() != pool.keys():
        raise ValueError("The independent pool must contain the same problems as the team evaluation")
    for problem, row in teams.items():
        reference = pool[problem]
        if any(reference[key] != row[key] for key in ("model", "checkpoint_step", "seed", "target", "settings")):
            raise ValueError(f"Independent pool does not match the evaluation for problem {problem}")
        if len(reference["seats"]) != row["n"] or any(
            len(seat) != row["independent_per_seat"] for seat in reference["seats"]
        ):
            raise ValueError(f"Independent pool has unequal or missing seat coverage for problem {problem}")
    # Count every completed independent attempt in the unit cost, including invalid or missing submissions.
    attempts = [attempt for row in pool.values() for seat in row["seats"] for attempt in seat]
    unit_cost = sum(attempt["completion_tokens"] for attempt in attempts) / len(attempts)
    if unit_cost == 0:
        raise ValueError("The independent pool generated zero completion tokens")
    rows = {}
    capped = 0
    for problem, row in sorted(teams.items()):
        seats = _seat_answers(pool[problem])
        target = tuple(row["target"])
        budget = row["inference_output_tokens"] / unit_cost
        lo, hi = math.floor(budget), math.ceil(budget)
        if hi > sum(map(len, seats)):
            capped += 1
            continue
        fraction = budget - lo
        rng = random.Random(problem)
        pass_score = _pass_at_budget(budget, seats, target)
        vote_score = _vote_at(lo, seats, target, rng, vote_draws)
        if hi > lo:
            vote_score += fraction * (_vote_at(hi, seats, target, rng, vote_draws) - vote_score)
        scores = {"single": _pass_at(1, seats, target), "pass_at_budget": pass_score, "vote_at_budget": vote_score}
        rows[problem] = {
            "equivalent_attempts": budget,
            "team_success": float(row["success"]),
            **scores,
            **{f"margin_over_{name}": float(row["success"]) - value for name, value in scores.items()},
        }
    return rows, {
        "independent_attempts": len(attempts),
        "independent_invalid_frac": sum(a["answer"] is None for a in attempts) / len(attempts),
        "independent_completion_tokens_per_attempt": unit_cost,
        "capped_problems": capped,
        "graded_problems": len(rows),
    }


def estimate(values):
    """Mean and paired percentile-bootstrap interval over problems, conditional on the recorded reference pool."""
    values = np.asarray(list(values), dtype=float)
    samples = np.random.default_rng(0).choice(values, size=(2000, len(values))).mean(axis=1)
    return {"mean": float(values.mean()), "ci95": np.quantile(samples, [0.025, 0.975]).tolist(), "n": len(values)}


def compare_checkpoints(current, previous, current_ladder, previous_ladder):
    problems = sorted(current.keys() & previous.keys())
    if not problems:
        raise ValueError("Checkpoint evaluations have no problems in common")
    for problem in problems:
        a, b = current[problem], previous[problem]
        if any(a[key] != b[key] for key in ("seed", "target", "n")) or (
            "settings" in b and a["settings"] != b["settings"]
        ):
            raise ValueError(f"Checkpoint evaluation settings or task differ for problem {problem}")
    result = {
        "settings_verified": all("settings" in previous[p] for p in problems),
        "success": estimate(float(current[p]["success"]) - float(previous[p]["success"]) for p in problems),
        "inference_output_tokens": estimate(
            current[p]["inference_output_tokens"]
            - (
                previous[p]["inference_output_tokens"]
                if "inference_output_tokens" in previous[p]
                else previous[p]["tokens"]
            )
            for p in problems
        ),
    }
    matched = [p for p in problems if p in current_ladder and p in previous_ladder]
    if matched:
        for key in ("margin_over_pass_at_budget", "margin_over_vote_at_budget"):
            result[key] = estimate(current_ladder[p][key] - previous_ladder[p][key] for p in matched)
    return result


def decompose_pass_margin(current, previous, reference_pool, unit_cost):
    """Split the pass@k margin change on one fixed independent pool into accuracy and cost terms."""
    problems = sorted(current.keys() & previous.keys() & reference_pool.keys())
    rows = []
    for problem in problems:
        a, b = current[problem], previous[problem]
        seats = _seat_answers(reference_pool[problem])
        budget_a, budget_b = (row["inference_output_tokens"] / unit_cost for row in (a, b))
        if max(budget_a, budget_b) > sum(map(len, seats)):
            continue
        target = tuple(a["target"])
        pass_a, pass_b = (_pass_at_budget(budget, seats, target) for budget in (budget_a, budget_b))
        accuracy = float(a["success"]) - float(b["success"])
        cost = pass_b - pass_a
        rows.append(
            {
                "accuracy": accuracy,
                "cost": cost,
                "margin_change": accuracy + cost,
                "current_margin_at_previous_budget": float(a["success"]) - pass_b,
            }
        )
    return {
        "capped_problems": len(problems) - len(rows),
        "graded_problems": len(rows),
        **({key: estimate(row[key] for row in rows) for key in rows[0]} if rows else {}),
    }
