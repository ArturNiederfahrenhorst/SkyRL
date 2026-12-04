"""Vanillux2 with Tmax's training-time command limits, for harbor_skycap.

Tmax's training environment (`open_instruct/environments/swerl_vanillux_sandbox.py:65-114`) runs each bash command
detached in its own session with stdin from /dev/null, its output in hidden files and a 2 GiB address-space limit,
and ends the rollout at reward 0 when a command hits its deadline. Vanillux2 as published sends the command through
Harbor's exec directly, so on Daytona a command that backgrounds a process (`python server.py &`) holds the exec
open until the agent timeout, and a command timeout only ends that one action.

`TmaxTrainingAgent` ports that wrapper and adds the two reports core harbor_skycap reads:

- Each command runs under `_command_script`: `setsid`, stdin /dev/null, output to files under Vanillux2's state dir,
  `ulimit -v` (`command_memory_limit_kb`, 2 GiB), and a watchdog in the script itself that kills the command's
  process group at `command_timeout` (TERM, then KILL after 1 s) and returns what the command printed so far, after
  Tmax's `Command timed out after <n>s.` line on stderr. The deadline is enforced here rather than by the backend
  because Daytona's `timeout <n> bash -c ...` signals only the outer shell; Harbor's exec timeout is kept as a
  safety net `_BACKEND_GRACE_SEC` later.
- With `end_on_command_timeout` (default), a command timeout ends the run, unsubmitted, as in Tmax's training.
- `run` reports `context.metadata["submitted"]`: true when the run stopped on the submit marker, in the command
  (Vanillux2's `done` action) or its output. Use with `generator.require_submission=true`.

Kwargs (Harbor's `agent.kwargs`): Vanillux2's, plus `end_on_command_timeout: bool = True` and
`command_memory_limit_kb: int | None = 2097152` (None or 0 disables the limit).
"""

from __future__ import annotations

import shlex
import uuid
from typing import Any

import Vanillux2Agent.agent as vanillux2
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from rl_data.generator.sample_solutions import SUBMIT_MARKER
from Vanillux2Agent.agent import Vanillux2Agent, _CommandResult

_BACKEND_GRACE_SEC = 30
_TIMEOUT_EXIT_CODE = 124
_DEFAULT_MEMORY_LIMIT_KB = 2 * 1024 * 1024


class _CommandTimedOut(Exception):
    pass


def _command_script(inner: str, *, deadline_sec: int, memory_limit_kb: int | None, state_dir: str, marker: str) -> str:
    """The bash script one command runs as. Exit code: the command's, or 124 without `marker` when the watchdog or
    a signal to this script ended it. `marker` is written only when the command itself exited 124."""
    q = shlex.quote
    ulimit = f"ulimit -v {int(memory_limit_kb)} 2>/dev/null || true\n" if memory_limit_kb else ""
    return f"""mkdir -p {q(state_dir)} 2>/dev/null
_vx_out="$(mktemp {q(state_dir)}/.out.XXXXXX)" && _vx_err="$(mktemp {q(state_dir)}/.err.XXXXXX)" || exit 125
_vx_pid=""
_vx_dog=""
_vx_kill_group() {{
    kill -"$1" -- "-$2" 2>/dev/null || kill -"$1" "$2" 2>/dev/null || true
}}
_vx_collect() {{
    cat "$_vx_out"
    cat "$_vx_err" >&2
    rm -f "$_vx_out" "$_vx_err"
}}
_vx_cancel() {{
    trap '' HUP INT TERM USR1
    [ -n "$_vx_dog" ] && _vx_kill_group KILL "$_vx_dog"
    if [ -n "$_vx_pid" ]; then
        # The command runs in its own session; this reaches the children it started, servers included.
        _vx_kill_group TERM "$_vx_pid"
        sleep 1
        _vx_kill_group KILL "$_vx_pid"
        wait "$_vx_pid" 2>/dev/null
    fi
    [ "$1" = {_TIMEOUT_EXIT_CODE} ] && printf 'Command timed out after %ss.\\n' {int(deadline_sec)} >&2
    _vx_collect
    exit "$1"
}}
trap '_vx_cancel {_TIMEOUT_EXIT_CODE}' USR1
trap '_vx_cancel 129' HUP
trap '_vx_cancel 130' INT
trap '_vx_cancel 143' TERM
# Output to files, so a backgrounded child holds a file, not the exec's pipe, and the exec returns.
(
trap - HUP INT QUIT TERM USR1
{ulimit}if command -v setsid >/dev/null 2>&1; then exec setsid bash -c {q(inner)}; fi
exec bash -c {q(inner)}
) >"$_vx_out" 2>"$_vx_err" </dev/null &
_vx_pid=$!
_vx_self=$$
(
trap - HUP INT QUIT TERM USR1
if command -v setsid >/dev/null 2>&1; then
    exec setsid bash -c "sleep {int(deadline_sec)}; kill -USR1 $_vx_self"
fi
exec bash -c "sleep {int(deadline_sec)}; kill -USR1 $_vx_self"
) >/dev/null 2>&1 </dev/null &
_vx_dog=$!
wait "$_vx_pid"
_vx_ec=$?
trap '' USR1
_vx_kill_group KILL "$_vx_dog"
trap - HUP INT TERM
[ "$_vx_ec" -eq {_TIMEOUT_EXIT_CODE} ] && printf '{_TIMEOUT_EXIT_CODE}\\n' > {q(marker)}
_vx_collect
exit "$_vx_ec"
"""


class TmaxTrainingAgent(Vanillux2Agent):
    """Vanillux2 with Tmax's training-time command limits; reports `context.metadata["submitted"]`."""

    @staticmethod
    def name() -> str:
        return "tmax-training-agent"

    def version(self) -> str:
        return f"{super().version()}+tmax-training"

    def __init__(
        self,
        *args: Any,
        end_on_command_timeout: bool = True,
        command_memory_limit_kb: int | None = _DEFAULT_MEMORY_LIMIT_KB,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.end_on_command_timeout = end_on_command_timeout
        self.command_memory_limit_kb = command_memory_limit_kb
        self._submitted = False

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self._submitted = False
        try:
            await super().run(instruction, environment, context)
        except _CommandTimedOut:
            pass
        finally:
            context.metadata = {**(context.metadata or {}), "submitted": self._submitted}

    async def _execute_bash(self, command: str, environment: BaseEnvironment) -> _CommandResult:
        state_dir = vanillux2._STATE_DIR
        marker = f"{state_dir}/.exit124.{uuid.uuid4().hex}"
        script = _command_script(
            self._wrap_command(command),
            deadline_sec=self.command_timeout,
            memory_limit_kb=self.command_memory_limit_kb,
            state_dir=state_dir,
            marker=marker,
        )
        result = await environment.exec(command=script, timeout_sec=self.command_timeout + _BACKEND_GRACE_SEC)
        timed_out = False
        if result.return_code == _TIMEOUT_EXIT_CODE:
            probe = await environment.exec(
                command=f"if [ -f {shlex.quote(marker)} ]; then cat {shlex.quote(marker)}; rm -f {shlex.quote(marker)}; fi",
                timeout_sec=10,
            )
            if probe.return_code != 0:
                raise RuntimeError(
                    f"Could not inspect command completion status (probe exit_code={probe.return_code})."
                )
            timed_out = (probe.stdout or "").strip() != str(_TIMEOUT_EXIT_CODE)
        output = _CommandResult(result.stdout, result.stderr, result.return_code, timed_out)
        if timed_out and self.end_on_command_timeout:
            raise _CommandTimedOut  # before the submit check, as Tmax's environment orders them
        if SUBMIT_MARKER in command or SUBMIT_MARKER in (output.stdout or "") + (output.stderr or ""):
            self._submitted = True
        return output
