import os
from pathlib import Path
from typing import Any

# ``kimix.ui.printing`` is deferred (PEP 810) so importing this module — which
# happens on every CLI invocation via ``cli_impl.args`` — does not pull the
# printing stack (ctypes + the Windows console code-page setup) just to build a
# help string that only ``/help`` ever reads.
lazy from kimix.ui.printing import Color, colorful_text

curr_dir = Path(os.curdir)
if not curr_dir.is_absolute():
    curr_dir = curr_dir.absolute()

LSP_JSON = None
frame = 0
COMMENT = """Always write ' Start writen by AGENT ' comment before code, Always write ' End writen by AGENT ' comment after code"""


def _build_help_str() -> str:
    """Render :data:`HELP_STR` (deferred until ``/help`` is invoked).

    Building it at import time cost ~24 ``colorful_text()`` calls on every
    process start and — because the ANSI codes were baked in before
    ``--no_color`` was parsed — made ``/help`` print raw escape sequences in
    ``--no_color`` mode. Rendering on first access fixes both.
    """
    # Start writen by AGENT
    return f'''Command line options:
  -c, --clean - Delete cache file after quit
  --no_think - Disable thinking mode
  --no_yolo - Disable YOLO mode
  --no_color - Disable colorful print
  --manually-cot - Enable manually CoT mode
  -s, --skill-dir - Specify custom skill directory
  --config - Specify a JSON config file (see config_example.json for example)
  --sub_agent - Specify a JSON config file for the sub_agent sub-provider
  --planner - Specify a JSON config file for the planner sub-provider
  --researcher - Specify a JSON config file for the researcher sub-provider
  --middle - Run the Kimix middle-end (multi-provider OpenAI relay; requires --config)
  --host <host> / --port <port> - Middle bind address (override _middle.host/port)
  --token <token> - Require Authorization: Bearer <token>
  --allow-remote - Allow non-loopback bind (also requires --token)
    --doctor - Probe a running middle from the config and print version/port
    --reset-state - Delete middle state cache before start
    --analyze - Enable middle analyze mode (off by default)
    --analyze-output <path> - Write the analyze report to this file (implies --analyze)
    --analyze-format <auto|json|markdown> - Analyze report format (default auto)

Available commands:
  {colorful_text('/file:<path>', fg=Color.YELLOW)} - Load a file and execute its content line by line
  <path> - Same as /file:<path>
  {colorful_text('/todo:<path>', fg=Color.YELLOW)} - Scan code file for TODO comments and prompt agent to implement them
  {colorful_text('/clear (or /clr)', fg=Color.YELLOW)} - Clear the conversation context
  {colorful_text('/exit', fg=Color.YELLOW)} - Exit the program
  {colorful_text('/help', fg=Color.YELLOW)} - Show this help message
  {colorful_text('/context', fg=Color.YELLOW)} - Print context usage
  {colorful_text('/fix:<command>', fg=Color.YELLOW)}  - Run a command and fix errors if any
  {colorful_text('/txt (or /t)', fg=Color.YELLOW)} - Input multiple line text (end with /end or /e, cancel with /cancel or /cl)
  {colorful_text('/init', fg=Color.YELLOW)} - Initialize default LLM config
  {colorful_text('/config:<path.json>', fg=Color.YELLOW)} - Reload config from a JSON file (like --config), re-create default session
      {colorful_text('/compact (or /cpt)', fg=Color.YELLOW)} - Compact conversation context
    {colorful_text('/distill[:dry-run|draft|active|base=<rev>|<focus>]', fg=Color.YELLOW)} - Distill context into RepoMem Git-anchored memories (draft by default)
  {colorful_text('/subagent:<on|off>', fg=Color.YELLOW)} - Enable or disable subagent tools in this session
  {colorful_text('/continue', fg=Color.YELLOW)} - Let the agent continue its unfinished work in the current session
  {colorful_text('/goal (or /g)', fg=Color.YELLOW)} / {colorful_text('/goal:strict (or /g:strict)', fg=Color.YELLOW)} - Run one multiline goal with verification (light: honesty report + anti-hallucination/diff guards; strict: adds independent read-only verifier). End with /end or /e, cancel with /cancel or /cl. Repeat inside /txt to queue goals.
  {colorful_text('/export:<path>', fg=Color.YELLOW)}  - Export session messages to file
  {colorful_text('/resume:<id>', fg=Color.YELLOW)} - Close current session and resume a session by ID
  {colorful_text('/store:<id>', fg=Color.YELLOW)} - Copy the current session to a new named session
  {colorful_text('/load:<id>', fg=Color.YELLOW)} - Copy a named session into a new anonymous session
  {colorful_text('/sessions', fg=Color.YELLOW)} - List resumable sessions for the current working directory
  {colorful_text('/reflection', fg=Color.YELLOW)} - Reflect on current context and refactor agent source code
  {colorful_text('/reflection_bash:<path>', fg=Color.YELLOW)} - Write a prompt reviewing the bash IR parser against this session's bash calls
  {colorful_text('/reflection_<tool>:<path>', fg=Color.YELLOW)} - Write a review prompt for one builtin tool (pwsh, python, job_output, todo_list, read, read_image, write, edit, subagent, list_agents, grep, fetch_url, web_search)
  {colorful_text('/supervisor[:<name>] (or /super[:<name>])', fg=Color.YELLOW)} - Plan, implement, and review a task; a named run resumes after failure
  {colorful_text('/plan', fg=Color.YELLOW)} - Plan a long-term task, step-by-step, then execute
  {colorful_text('/cmd:<command>', fg=Color.YELLOW)}  - Execute system command
  {colorful_text('/code:<path> [args...]', fg=Color.YELLOW)}  - Run a script file with optional arguments
  {colorful_text('/usage[:<number>]', fg=Color.YELLOW)} - Report token usage of every api key (or one account)
  {colorful_text('/api[:<number>]', fg=Color.YELLOW)} - Show or switch the active api key (multi-account providers)

Or enter any prompt to send to the agent.

Press <Tab> after '/' to complete commands and arguments.
'''
    # End writen by AGENT


def __getattr__(name: str) -> Any:
    """Resolve ``HELP_STR`` on first access (PEP 562)."""
    if name == "HELP_STR":
        value = _build_help_str()
        globals()["HELP_STR"] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


CLEAN_MODE: bool | None = None
