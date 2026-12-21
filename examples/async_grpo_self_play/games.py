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

"""Two-player text games for self-play: tic-tac-toe and Kuhn poker.

A game is played by two players, seats 0 and 1. Each player sees its own view of the game as chat messages: the rules
once, then one message per turn with what happened since its last move and its legal actions. A player may reason
before it moves, and its reply must end with its move in brackets, such as `[4]` or `[bet]`. A reply that doesn't end
with a legal move, including one cut off before its move, ends the game: the player who made it gets
`ILLEGAL_MOVE_REWARD` and the other one 0. Otherwise the rewards are zero-sum: in tic-tac-toe 1 for a win and -1 for a
loss, in Kuhn poker the chips won or lost in the hand.
"""

import functools
import random
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field


ILLEGAL_MOVE_REWARD = -2.0
# The move closes the reply: a `[...]` followed only by whitespace or Markdown emphasis and punctuation
MOVE = re.compile(r"\[\s*([A-Za-z0-9]+)\s*\][\s*_`.!]*$")


def parse_move(reply: str) -> str | None:
    """The move a reply ends with, or `None` if it doesn't end with one (for example when it was cut off)."""
    match = MOVE.search(reply)
    return match.group(1).lower() if match else None


class Game:
    """One game. Subclasses set `rules` and implement the state, `legal_actions`, `_apply` and `_news`."""

    rules: str
    OUTCOMES: tuple[str, ...]  # how a game can end

    def __init__(self):
        self.history: list[tuple[int, str]] = []  # (seat, action) of every move so far
        self.current_player: int | None = 0  # None once the game is over
        self.rewards: dict[int, float] = {0: 0.0, 1: 0.0}
        self.outcome = ""
        self.winner: int | None = None  # the winner, or the player that made an illegal move
        self._seen = {0: 0, 1: 0}  # moves of the history each seat has been shown
        self._shown: set[int] = set()  # seats that got their first observation

    def legal_actions(self) -> list[str]:
        raise NotImplementedError

    def _apply(self, action: str) -> None:
        """Play a legal action of `current_player`, and set `current_player`, `rewards` and `outcome`."""
        raise NotImplementedError

    def _news(self, seat: int, moves: list[tuple[int, str]], first: bool) -> str:
        """What `seat` learns before its turn: on its `first` turn its setup, then the moves it hasn't seen yet."""
        raise NotImplementedError

    def observation(self, seat: int) -> str:
        news = self._news(seat, self.history[self._seen[seat] :], first=seat not in self._shown)
        self._seen[seat] = len(self.history)
        self._shown.add(seat)
        actions = ", ".join(f"[{action}]" for action in self.legal_actions())
        return f"{news}\n\nYour legal moves: {actions}. End your reply with the one you play."

    def step(self, reply: str) -> None:
        action = parse_move(reply)
        seat = self.current_player
        if action not in self.legal_actions():
            self.current_player = None
            self.rewards = {seat: ILLEGAL_MOVE_REWARD, 1 - seat: 0.0}
            self.outcome, self.winner = "illegal", seat
            return
        self.history.append((seat, action))
        self._apply(action)


class TicTacToe(Game):
    rules = (
        "You are playing tic-tac-toe. The cells of the 3x3 board are numbered 0 to 8, row by row. Players take turns "
        "placing their mark in an empty cell, and the first to get three marks in a row, column or diagonal wins. If "
        "the board fills up with no line, the game is a draw. On your turn, you may think it through in a few sentences, "
        "then end your reply with the cell you play in brackets, such as [4]. A reply that doesn't end with a legal "
        "cell loses the game."
    )
    LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
    MARKS = ("X", "O")  # seat 0 plays X and moves first
    OUTCOMES = ("win", "draw", "illegal")

    def __init__(self, deal=None):
        super().__init__()
        self.cells = [""] * 9

    def legal_actions(self) -> list[str]:
        return [str(i) for i in range(9) if not self.cells[i]]

    def _apply(self, action: str) -> None:
        seat = self.current_player
        self.cells[int(action)] = self.MARKS[seat]
        if any(self.cells[a] == self.cells[b] == self.cells[c] != "" for a, b, c in self.LINES):
            self.current_player, self.outcome, self.winner = None, "win", seat
            self.rewards = {seat: 1.0, 1 - seat: -1.0}
        elif all(self.cells):
            self.current_player, self.outcome = None, "draw"
        else:
            self.current_player = 1 - seat

    def board(self) -> str:
        rows = [" | ".join(self.cells[i] or str(i) for i in range(r, r + 3)) for r in (0, 3, 6)]
        return "\n---------\n".join(rows)

    def _news(self, seat: int, moves: list[tuple[int, str]], first: bool) -> str:
        intro = ""
        if first:
            intro = f"You play {self.MARKS[seat]}"
            intro += ", you move first." if seat == 0 else f", your opponent plays {self.MARKS[1 - seat]}."
        played = " ".join(f"Your opponent played [{a}]." for s, a in moves if s != seat)
        return "\n".join(part for part in (intro, played, f"Board:\n{self.board()}") if part)


CARDS = ("J", "Q", "K")


class KuhnPoker(Game):
    rules = (
        "You are playing one hand of Kuhn poker. The deck has three cards: J, Q and K (K is the highest). Each player "
        "puts 1 chip in the pot and gets one card, which the other player doesn't see. Then the first player can "
        "[check] or [bet] 1 chip. After a check, the second player can [check] (the hands are shown) or [bet] 1 chip. "
        "After a bet, the other player can [fold] (giving up the pot) or [call] by adding 1 chip (the hands are "
        "shown). When the hands are shown, the higher card wins the pot. Your goal is to win as many chips as possible. "
        "On your turn, you may think it through first, then end your reply with your action in brackets, such as [bet]."
    )
    CARDS = CARDS
    DEALS = [(a, b) for a in CARDS for b in CARDS if a != b]
    OUTCOMES = ("showdown", "fold", "illegal")

    def __init__(self, deal: tuple[str, str] | None = None):
        super().__init__()
        self.cards = deal or tuple(random.sample(self.CARDS, 2))  # cards of seats 0 and 1; seat 0 acts first

    def legal_actions(self) -> list[str]:
        facing_bet = bool(self.history) and self.history[-1][1] == "bet"
        return ["fold", "call"] if facing_bet else ["check", "bet"]

    def _apply(self, action: str) -> None:
        actions = [a for _, a in self.history]
        seat = self.current_player
        if actions == ["check", "check"] or actions[-1] == "call":
            stake = 2.0 if actions[-1] == "call" else 1.0
            winner = 0 if self.CARDS.index(self.cards[0]) > self.CARDS.index(self.cards[1]) else 1
            self.current_player, self.outcome, self.winner = None, "showdown", winner
            self.rewards = {winner: stake, 1 - winner: -stake}
        elif action == "fold":
            self.current_player, self.outcome, self.winner = None, "fold", 1 - seat
            self.rewards = {seat: -1.0, 1 - seat: 1.0}
        else:
            self.current_player = 1 - seat

    def _news(self, seat: int, moves: list[tuple[int, str]], first: bool) -> str:
        parts = []
        if first:
            position = "You act first." if seat == 0 else "Your opponent acts first."
            parts.append(f"Your card is {self.cards[seat]}. {position}")
        verbs = {"check": "checked", "bet": "bet 1 chip", "call": "called", "fold": "folded"}
        parts += [f"Your opponent {verbs[a]}." for s, a in moves if s != seat]
        return " ".join(parts)


GAMES = {"tictactoe": TicTacToe, "kuhn_poker": KuhnPoker}

# A player gets its seat and the new observation, and returns its reply
Player = Callable[[int, str], Awaitable[str]]


@dataclass
class GameResult:
    rewards: dict[int, float]
    outcome: str
    winner: int | None  # the winner, or the player that made an illegal move
    moves: dict[int, list[str]] = field(default_factory=lambda: {0: [], 1: []})


async def play_game(game: Game, players: dict[int, Player]) -> GameResult:
    moves = {0: [], 1: []}
    while game.current_player is not None:
        seat = game.current_player
        reply = await players[seat](seat, game.observation(seat))
        moves[seat].append(reply)
        game.step(reply)
    return GameResult(dict(game.rewards), game.outcome, game.winner, moves)


# Fixed opponents


def random_action(game: Game, rng: random.Random = random) -> str:
    return f"[{rng.choice(game.legal_actions())}]"


def _ttt_winner(cells: tuple[str, ...]) -> str | None:
    for a, b, c in TicTacToe.LINES:
        if cells[a] and cells[a] == cells[b] == cells[c]:
            return cells[a]
    return None


@functools.cache
def _minimax(cells: tuple[str, ...], me: str, opponent: str, my_turn: bool) -> int:
    winner = _ttt_winner(cells)
    if winner:
        return 1 if winner == me else -1
    empty = [i for i in range(9) if not cells[i]]
    if not empty:
        return 0
    mark = me if my_turn else opponent
    scores = [_minimax(cells[:i] + (mark,) + cells[i + 1 :], me, opponent, not my_turn) for i in empty]
    return max(scores) if my_turn else min(scores)


def minimax_action(game: TicTacToe) -> str:
    """A tic-tac-toe move that never loses, chosen at random among the best ones."""
    me = TicTacToe.MARKS[game.current_player]
    opponent = TicTacToe.MARKS[1 - game.current_player]
    cells = tuple(game.cells)
    scores = {i: _minimax(cells[:i] + (me,) + cells[i + 1 :], me, opponent, False) for i in range(9) if not cells[i]}
    best = max(scores.values())
    return f"[{random.choice([i for i, score in scores.items() if score == best])}]"


# Kuhn poker theory. An information set is what the acting player knows: its seat, its card and the actions so far.
# A strategy gives, for each one, the probability of the aggressive action ([bet] or [call]).
INFOSETS = [
    (seat, card, history)
    for seat, histories in ((0, ("", "check bet")), (1, ("check", "bet")))
    for card in KuhnPoker.CARDS
    for history in histories
]


def nash_strategy(alpha: float = 1 / 3) -> dict[tuple, float]:
    """The Nash equilibria of Kuhn poker, for `alpha` in [0, 1/3]. The first player loses 1/18 chip per hand."""
    first = {("J", ""): alpha, ("Q", ""): 0.0, ("K", ""): 3 * alpha}
    first |= {("J", "check bet"): 0.0, ("Q", "check bet"): alpha + 1 / 3, ("K", "check bet"): 1.0}
    second = {("J", "check"): 1 / 3, ("Q", "check"): 0.0, ("K", "check"): 1.0}
    second |= {("J", "bet"): 0.0, ("Q", "bet"): 1 / 3, ("K", "bet"): 1.0}
    return {(0, c, h): p for (c, h), p in first.items()} | {(1, c, h): p for (c, h), p in second.items()}


def _showdown(cards: tuple[str, str], stake: float) -> float:
    """Payoff of seat 0 when the hands are shown."""
    return stake if KuhnPoker.CARDS.index(cards[0]) > KuhnPoker.CARDS.index(cards[1]) else -stake


def _value(cards, strategy, seat0_choice=None, seat1_choice=None) -> float:
    """Expected payoff of seat 0 for one deal. A `*_choice` function replaces that seat's strategy with a pure one."""

    def p(seat, history):
        choice = seat0_choice if seat == 0 else seat1_choice
        if choice is not None:
            return float(choice(cards[seat], history))
        return strategy[(seat, cards[seat], history)]

    bet = p(0, "")
    after_check = p(1, "check")  # seat 1 bets after a check
    call_after_check_bet = p(0, "check bet")
    call_after_bet = p(1, "bet")
    check_line = (1 - after_check) * _showdown(cards, 1) + after_check * (
        call_after_check_bet * _showdown(cards, 2) - (1 - call_after_check_bet)
    )
    bet_line = call_after_bet * _showdown(cards, 2) + (1 - call_after_bet)
    return (1 - bet) * check_line + bet * bet_line


def best_response(strategy: dict[tuple, float], seat: int) -> dict[tuple, int]:
    """The pure strategy that wins the most playing `seat` against `strategy`: for each of its information sets
    (card, history), 1 for the aggressive action ([bet] or [call]) and 0 for the other one."""
    sign = 1 if seat == 0 else -1
    choices = {}
    # Decide the later information set first: seat 0 at "check bet", seat 1 has no later one
    later = ["check bet"] if seat == 0 else []
    earlier = [""] if seat == 0 else ["check", "bet"]
    for history in later + earlier:
        for card in KuhnPoker.CARDS:
            values = {}
            for action in (0, 1):
                trial = {**choices, (card, history): action}

                def choice(c, h, trial=trial):
                    return trial.get((c, h), 0)

                total = 0.0
                for cards in KuhnPoker.DEALS:
                    if cards[seat] != card:
                        continue
                    kwargs = {"seat0_choice": choice} if seat == 0 else {"seat1_choice": choice}
                    total += sign * _value(cards, strategy, **kwargs)
                values[action] = total
            choices[(card, history)] = max(values, key=values.get)
    return choices


def best_response_value(strategy: dict[tuple, float], seat: int) -> float:
    """What a best response playing `seat` wins per hand, on average over deals, against `strategy`."""
    sign = 1 if seat == 0 else -1
    choices = best_response(strategy, seat)

    def final(c, h):
        return choices[(c, h)]

    kwargs = {"seat0_choice": final} if seat == 0 else {"seat1_choice": final}
    return sum(sign * _value(cards, strategy, **kwargs) for cards in KuhnPoker.DEALS) / len(KuhnPoker.DEALS)


def exploitability(strategy: dict[tuple, float]) -> float:
    """Chips per hand that best responses win against `strategy` on average over both seats: 0 at a Nash equilibrium."""
    return (best_response_value(strategy, 0) + best_response_value(strategy, 1)) / 2


def average_strategy(strategies: list[dict[tuple, float]]) -> dict[tuple, float]:
    """The strategy that plays like a uniformly drawn one of `strategies` for the whole hand: at each information set,
    their betting probabilities averaged with weights the chance each one reaches it by its own earlier action (only
    seat 0 at "check bet" depends on one). This is the average strategy that fictitious play converges with."""
    average = {}
    for key in strategies[0]:
        seat, card, history = key
        reach = [1.0 if history != "check bet" else 1 - s[(seat, card, "")] for s in strategies]
        total = sum(reach)
        average[key] = sum(r * s[key] for r, s in zip(reach, strategies, strict=True)) / total if total else 0.5
    return average


def nash_action(game: KuhnPoker, alpha: float = 1 / 3) -> str:
    seat = game.current_player
    history = " ".join(action for _, action in game.history)
    aggressive = random.random() < nash_strategy(alpha)[(seat, game.cards[seat], history)]
    return f"[{game.legal_actions()[1 if aggressive else 0]}]"


def best_response_action(game: KuhnPoker, choices: dict[tuple, int]) -> str:
    """The move of a `best_response` strategy (`choices`) at the current point of the game."""
    history = " ".join(action for _, action in game.history)
    return f"[{game.legal_actions()[choices[(game.cards[game.current_player], history)]]}]"


def infoset_messages(seat: int, card: str, history: str) -> list[dict[str, str]]:
    """The chat a player sees at an information set, with its own earlier moves as assistant turns."""
    other = next(c for c in KuhnPoker.CARDS if c != card)
    game = KuhnPoker((card, other) if seat == 0 else (other, card))
    messages = [{"role": "system", "content": KuhnPoker.rules}]
    for action in history.split():
        if game.current_player == seat:
            messages.append({"role": "user", "content": game.observation(seat)})
            messages.append({"role": "assistant", "content": f"[{action}]"})
        game.step(f"[{action}]")
    messages.append({"role": "user", "content": game.observation(seat)})
    return messages
