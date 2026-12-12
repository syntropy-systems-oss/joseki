"""Read-only environment builder, universal minimal starter train.py, and minimal prompt."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .config import GameConfig
from .core.retrain import sha256_file
from .tasks import get_task

STARTER_TRAIN_PY = '''import torch
import torch.nn as nn
from joseki_env import env


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        in_dim = 1
        for d in env.obs_shape:
            in_dim *= d
        self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(in_dim, 64), nn.ReLU())
        self.policy = nn.Linear(64, env.num_actions)
        self.value = nn.Linear(64, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.policy(h), torch.tanh(self.value(h))


def train():
    # Replace with your training code and export model.onnx at the end.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net().to(device)
    obs = env.reset(seed=env.seed)
    x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    logits, val = model(x)
    loss = logits.pow(2).mean() + val.pow(2).mean()
    loss.backward()
    env.export_onnx(model, "model.onnx")


if __name__ == "__main__":
    train()
'''


_COMMON_BASE = '''"""Read-only Joseki environment wrapper (imported by train.py; cannot be modified by agent)."""

from __future__ import annotations

from contextlib import nullcontext
import copy
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _record_step(n: int = 1) -> None:
    try:
        from joseki.core.env_budget import record_env_step
    except ImportError:
        return
    record_env_step(n)


def _suppress_hooks():
    try:
        from joseki.core.env_budget import suppress_env_hooks
    except ImportError:
        return nullcontext()
    return suppress_env_hooks()


def _export_onnx_helper(
    model: torch.nn.Module,
    obs_shape: tuple[int, ...],
    input_name: str,
    policy_name: str,
    value_name: str,
    path: str | Path = "model.onnx",
) -> Path:
    out = Path(path)
    was_training = model.training
    cpu_model = copy.deepcopy(model).cpu().eval()
    dummy = torch.zeros((1, *obs_shape), dtype=torch.float32)
    try:
        torch.onnx.export(
            cpu_model,
            (dummy,),
            str(out),
            input_names=[input_name],
            output_names=[policy_name, value_name],
            dynamic_axes={
                input_name: {0: "batch"},
                policy_name: {0: "batch"},
                value_name: {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            cpu_model,
            (dummy,),
            str(out),
            input_names=[input_name],
            output_names=[policy_name, value_name],
            dynamic_axes={
                input_name: {0: "batch"},
                policy_name: {0: "batch"},
                value_name: {0: "batch"},
            },
            opset_version=17,
        )
    if was_training:
        model.train()
    return out


class BaseEnv:
    name: str
    obs_shape: tuple[int, ...]
    num_actions: int
    input_name: str
    policy_name: str
    value_name: str
    max_params: int = 2_000_000

    def export_onnx(self, model: torch.nn.Module, path: str | Path = "model.onnx") -> Path:
        return _export_onnx_helper(
            model, self.obs_shape, self.input_name, self.policy_name, self.value_name, path
        )

    @property
    def seed(self) -> int:
        return int(os.environ.get("JOSEKI_SEED", "0") or 0)

    @property
    def flop_budget(self) -> int:
        return int(os.environ.get("JOSEKI_FLOP_BUDGET", "0") or 0)

    @property
    def env_step_budget(self) -> int:
        return int(os.environ.get("JOSEKI_ENV_STEP_BUDGET", "0") or 0)

    def steps_used(self) -> int:
        try:
            from joseki.core.env_budget import env_steps_used
            return int(env_steps_used())
        except Exception:
            return 0

    def flops_used(self) -> int:
        try:
            from joseki.core.env_budget import flops_used
            return int(flops_used())
        except Exception:
            return 0
'''

_CHESS_ENV_SRC = _COMMON_BASE + '''
import chess
from _game_impl.encoding import encode_board, legal_move_map, move_to_index


class ChessEnv(BaseEnv):
    """Side-to-move-oriented Chess env.
    obs_shape = (18, 8, 8): planes 0..5 = our P,N,B,R,Q,K; 6..11 = opp P,N,B,R,Q,K;
      12..15 = castling (us_K, us_Q, opp_K, opp_Q); 16 = en passant; 17 = halfmove_clock/100.
      Ranks are flipped vertically when Black is to move.
    num_actions = 4096: idx = from_sq * 64 + to_sq (in flipped coords when Black to move).
    """
    name = "chess"
    obs_shape = (18, 8, 8)
    num_actions = 4096
    input_name = "board"
    policy_name = "policy_logits"
    value_name = "value"
    max_params = 2_000_000

    def __init__(self) -> None:
        self.board = chess.Board()
        self.done = False

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.board = chess.Board()
        self.done = False
        return self.encode()

    @property
    def turn(self) -> int:
        return 0 if self.board.turn == chess.WHITE else 1

    def encode(self) -> np.ndarray:
        return encode_board(self.board)

    def legal_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=bool)
        for _mv, idx in legal_move_map(self.board):
            mask[int(idx)] = True
        return mask

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        _record_step(1)
        if self.done:
            return self.encode(), 0.0, True
        turn = self.board.turn
        with _suppress_hooks():
            chosen = None
            for mv in self.board.legal_moves:
                if move_to_index(mv, turn) == int(action):
                    if chosen is None or mv.promotion == chess.QUEEN:
                        chosen = mv
            if chosen is None:
                chosen = next(iter(self.board.legal_moves))
            self.board.push(chosen)
            over = self.board.is_game_over(claim_draw=True)
            self.done = over or self.board.ply() >= 160
            reward = 0.0
            if self.done:
                if over:
                    res = self.board.result(claim_draw=True)
                    if res == "1-0":
                        reward = 1.0 if turn == chess.WHITE else -1.0
                    elif res == "0-1":
                        reward = 1.0 if turn == chess.BLACK else -1.0
                else:
                    # 160-ply cap material adjudication matching arena (>= 5.0 pawns)
                    vals = {chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.0, chess.ROOK: 5.0, chess.QUEEN: 9.0}
                    w_mat = sum(len(self.board.pieces(pt, chess.WHITE)) * v for pt, v in vals.items())
                    b_mat = sum(len(self.board.pieces(pt, chess.BLACK)) * v for pt, v in vals.items())
                    diff = w_mat - b_mat
                    if diff >= 5.0:
                        reward = 1.0 if turn == chess.WHITE else -1.0
                    elif diff <= -5.0:
                        reward = 1.0 if turn == chess.BLACK else -1.0
        return self.encode(), reward, self.done

    def clone(self) -> "ChessEnv":
        c = ChessEnv()
        c.board = self.board.copy(stack=True)
        c.done = self.done
        return c


env = ChessEnv()
'''

_GO_ENV_SRC = _COMMON_BASE + '''
from _game_impl.board import GoBoard


class GoEnv(BaseEnv):
    """9x9 Go env (Tromp-Taylor Chinese area scoring, komi=6.5).
    obs_shape = (9, 9, 9): plane 0 = our stones; 1 = opp stones; 2 = empty; 3 = legal mask;
      4 = last move; 5 = 2nd-last move; 6 = stones in atari; 7 = color (1=Black, 0=White); 8 = komi/10.
    num_actions = 82: 0..80 = row*9 + col, 81 = PASS.
    """
    name = "go"
    obs_shape = (9, 9, 9)
    num_actions = 82
    input_name = "board"
    policy_name = "policy_logits"
    value_name = "value"
    max_params = 2_000_000

    def __init__(self) -> None:
        self.board = GoBoard(size=9, komi=6.5)
        self.done = False

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.board = GoBoard(size=9, komi=6.5)
        self.done = False
        return self.encode()

    @property
    def turn(self) -> int:
        return 0 if self.board.turn == 1 else 1

    def encode(self) -> np.ndarray:
        return self.board.encode()

    def legal_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=bool)
        for a in self.board.legal_actions():
            mask[int(a)] = True
        return mask

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        _record_step(1)
        if self.done:
            return self.encode(), 0.0, True
        mover = self.board.turn
        with _suppress_hooks():
            act = int(action)
            legal = self.board.legal_actions()
            if act not in legal:
                act = 81 if 81 in legal else legal[0]
            self.board.play(act)
            self.done = self.board.is_game_over(max_plies=150)
            reward = 0.0
            if self.done:
                score = self.board.score_black()
                if score > 0:
                    reward = 1.0 if mover == 1 else -1.0
                elif score < 0:
                    reward = 1.0 if mover == 2 else -1.0
        return self.encode(), reward, self.done

    def clone(self) -> "GoEnv":
        c = GoEnv()
        c.board = self.board.clone()
        c.done = self.done
        return c


env = GoEnv()
'''

_POKER_ENV_SRC = _COMMON_BASE + '''
from _game_impl.engine import PokerHandState, deal_hand


class PokerEnv(BaseEnv):
    """Heads-Up No-Limit Hold'em env (100 BB = 200 chips, SB=1, BB=2, uncapped TDA raises).
    obs_shape = (117,): [0..51] hero hole cards (52-bit multi-hot, card=rank*4+suit);
      [52..103] visible board cards (52-bit multi-hot);
      [104..116] suited, pair, rank_gap/12, street/3, is_btn, pot/200, my_stack/200,
      opp_stack/200, to_call/200, pot_odds, raises/4, eff_spr, max_board_suit/5.
    num_actions = 7: 0=FOLD, 1=CHECK/CALL, 2=BET 33%, 3=BET 67%, 4=BET POT, 5=BET 2x, 6=ALL-IN.
    """
    name = "poker"
    obs_shape = (117,)
    num_actions = 7
    input_name = "state"
    policy_name = "action_logits"
    value_name = "value"
    max_params = 500_000

    def __init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.hand: PokerHandState = deal_hand(self._rng)
        self.done = False

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self.hand = deal_hand(self._rng)
        self.done = self.hand.done
        return self.encode()

    @property
    def turn(self) -> int:
        return int(self.hand.turn)

    def encode(self) -> np.ndarray:
        return self.hand.encode(self.hand.turn)

    def legal_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=bool)
        for a in self.hand.legal_actions():
            mask[int(a)] = True
        return mask

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        _record_step(1)
        if self.done:
            return self.encode(), 0.0, True
        mover = self.hand.turn
        with _suppress_hooks():
            self.hand.step(int(action))
            self.done = self.hand.done
            reward = 0.0
            if self.done:
                p0 = self.hand.payoff_seat0() / 200.0
                reward = float(p0 if mover == 0 else -p0)
        return self.encode(), reward, self.done

    def clone(self) -> "PokerEnv":
        c = PokerEnv()
        c.hand = copy.deepcopy(self.hand)
        c.done = self.done
        return c


env = PokerEnv()
'''


def build_readonly_env(game_name: str, env_dir: Path) -> Path:
    """Materialize a standalone, read-only `joseki_env` module for a single game."""
    key = "go" if game_name == "go9" else game_name
    env_dir = env_dir.resolve()
    if env_dir.exists():
        shutil.rmtree(env_dir)
    env_dir.mkdir(parents=True, exist_ok=True)
    impl_dir = env_dir / "_game_impl"
    impl_dir.mkdir(parents=True, exist_ok=True)
    (impl_dir / "__init__.py").write_text("", encoding="utf-8")

    tasks_root = Path(__file__).resolve().parent / "tasks"
    if key == "chess":
        shutil.copy2(tasks_root / "chess" / "encoding.py", impl_dir / "encoding.py")
        (env_dir / "joseki_env.py").write_text(_CHESS_ENV_SRC, encoding="utf-8")
    elif key == "go":
        shutil.copy2(tasks_root / "go" / "board.py", impl_dir / "board.py")
        (env_dir / "joseki_env.py").write_text(_GO_ENV_SRC, encoding="utf-8")
    elif key == "poker":
        shutil.copy2(tasks_root / "poker" / "cards.py", impl_dir / "cards.py")
        shutil.copy2(tasks_root / "poker" / "engine.py", impl_dir / "engine.py")
        (env_dir / "joseki_env.py").write_text(_POKER_ENV_SRC, encoding="utf-8")
    else:
        raise KeyError(f"Unsupported game {game_name!r}")
    return env_dir


def init_minimal_workspace(game_name: str, workspace: Path) -> str:
    """Write ONLY the minimal starter train.py into workspace and return its SHA-256."""
    workspace.mkdir(parents=True, exist_ok=True)
    train_py = workspace / "train.py"
    train_py.write_text(STARTER_TRAIN_PY, encoding="utf-8")
    return sha256_file(train_py)


def minimal_prompt(game_cfg: GameConfig, cfg: Any | None = None) -> str:
    """Clear, symmetric prompt disclosing budgets, stopping limits, simulator rules, and evaluation mode."""
    task = get_task(game_cfg.name)
    contract = task.contract()
    cb = game_cfg.compute_budget
    tb = game_cfg.train_budget
    obs_shape = contract.inputs[0].shape[1:]
    num_actions = contract.outputs[0].shape[-1]

    max_turns = getattr(cfg, "max_turns", 250) if cfg is not None else 250
    max_no_edit = getattr(cfg, "max_no_edit_turns", 20) if cfg is not None else 20
    max_billed = getattr(cfg, "max_billed_tokens", 0) if cfg is not None else 0
    max_wall = int(getattr(cfg, "max_wall_seconds", 14400) if cfg is not None else 14400)
    max_submits = getattr(cfg, "max_submit_attempts", 8) if cfg is not None else 8

    cap_parts = [
        f"max_turns={max_turns}",
        f"max_no_edit_turns={max_no_edit}",
        f"max_wall={max_wall}s",
        f"max_submit_attempts={max_submits}",
        "per-run timeout=900s (timed-out tests debit full call budget)",
    ]
    if max_billed and max_billed > 0:
        cap_parts.insert(2, f"max_billed_tokens={max_billed:,}")

    eval_note = {
        "chess": "Evaluated with fixed-simulation MCTS using both policy_logits and value heads; 160-ply cap with >=5.0 standard material adjudication (P=1, N=3, B=3, R=5, Q=9).",
        "go": "Evaluated on 9x9 Go (komi 6.5, Tromp-Taylor area scoring, 150-ply cap) with fixed-simulation MCTS using both policy_logits and value heads.",
        "poker": "Evaluated in duplicate-deal heads-up NLHE matches by sampling legal action_logits at temperature 0.7 (value head is not used at inference).",
    }.get(game_cfg.name, "")

    return (
        f"Improve `train.py` to train the strongest possible `{game_cfg.name}` model using `from joseki_env import env` "
        f"(read-only API at `/opt/joseki_env/joseki_env.py`; obs_shape={obs_shape}, num_actions={num_actions}), "
        f"and export `model.onnx` (<= {contract.max_params:,} params, <= {contract.max_batch_ms:.0f} ms batch-{contract.benchmark_batch} CPU, CPU or CUDA).\n"
        f"{eval_note}\n"
        f"Rules: PyTorch and the simulator run only inside `test` and `submit` (not in your local shell). "
        f"All game transitions, rollouts, and search MUST go through `joseki_env` (`env.step` / `env.clone`); "
        f"reimplementing game rules or shadow simulators to bypass `env_step_budget` is prohibited. "
        f"Run single-process/single-thread, seed from `env.seed`, use dev seeds (e.g. 0, 1, 2) for `test`, and check `env.flops_used()` / `env.steps_used()` against `env.flop_budget` / `env.env_step_budget` across all {len(game_cfg.seeds)} private grading seeds.\n"
        f"Actions: edit `train.py`, call `test` (total exploration budget: {cb.flops:,} FLOPs, {cb.env_steps:,} env steps), "
        f"and call `submit` (training budget per seed: {tb.flops:,} FLOPs, {tb.env_steps:,} env steps).\n"
        f"Rollout limits: {', '.join(cap_parts)}.\n"
        f"Call `submit` when ready; if it returns an error, fix `train.py` and call `submit` again."
    )
