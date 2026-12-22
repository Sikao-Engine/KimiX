#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_FILE="${BASE_DIR}/terminal_bench_2_tasks_default.txt"
DEFAULT_BENCH_DIR="${BASE_DIR}/../terminal_bench_2_cache"
BENCH_DIR="${TERMINAL_BENCH_2_DIR:-$DEFAULT_BENCH_DIR}"
REPO_ROOT="$(cd "${BASE_DIR}/../.." && pwd)"
WHEEL_DIR="${KIMI_CLI_WHEEL_DIR:-${REPO_ROOT}/dist/accuracy_smoke}"
JOBS_DIR="${HARBOR_JOBS_DIR:-${REPO_ROOT}/jobs}"
MODEL="${HARBOR_MODEL:-kimi/kimi-for-coding}"
AGENT_IMPORT_PATH="${HARBOR_AGENT_IMPORT_PATH:-tests_ai.accuracy_smoke.local_kimi_cli_agent:LocalKimiCli}"
GH_MIRROR_PREFIX="${GH_MIRROR_PREFIX:-}"
UV_PYTHON="${UV_PYTHON:-$(command -v python3)}"
UV_PYTHON_INSTALL_MIRROR="${UV_PYTHON_INSTALL_MIRROR:-}"

if ! command -v harbor >/dev/null 2>&1; then
  echo "harbor is not installed. Run prepare_env.sh first." >&2
  exit 1
fi

if [ ! -f "${TASK_FILE}" ]; then
  echo "Task file not found: ${TASK_FILE}" >&2
  exit 1
fi

if [ ! -f "${BENCH_DIR}/README.md" ]; then
  echo "Terminal-Bench-2 not found in ${BENCH_DIR}" >&2
  echo "Run prepare_env.sh or set TERMINAL_BENCH_2_DIR." >&2
  exit 1
fi

if [ -z "${KIMI_API_KEY:-}" ] && [ -z "${MOONSHOT_API_KEY:-}" ]; then
  echo "Missing API key. Set KIMI_API_KEY or MOONSHOT_API_KEY first." >&2
  echo 'Example: export KIMI_API_KEY="your_api_key"' >&2
  exit 1
fi

mkdir -p "${WHEEL_DIR}"
echo "Building local kimi-cli wheel into ${WHEEL_DIR}"
if [ -n "${GH_MIRROR_PREFIX}" ] && [ -z "${UV_PYTHON_INSTALL_MIRROR}" ]; then
  UV_PYTHON_INSTALL_MIRROR="${GH_MIRROR_PREFIX}https://github.com/astral-sh/python-build-standalone/releases/download"
fi
echo "Using UV_PYTHON=${UV_PYTHON}"
if [ -n "${UV_PYTHON_INSTALL_MIRROR}" ]; then
  echo "Using UV_PYTHON_INSTALL_MIRROR=${UV_PYTHON_INSTALL_MIRROR}"
fi
UV_PYTHON="${UV_PYTHON}" UV_PYTHON_INSTALL_MIRROR="${UV_PYTHON_INSTALL_MIRROR}" \
  uv build --package kimi-cli --out-dir "${WHEEL_DIR}" >/dev/null
KIMI_CLI_WHEEL_PATH="$(ls -t "${WHEEL_DIR}"/*.whl | head -n 1)"

echo "Using local kimi-cli wheel: ${KIMI_CLI_WHEEL_PATH}"

mkdir -p "${JOBS_DIR}"
SUMMARY_TSV="${BASE_DIR}/accuracy_smoke_rewards_$(date +%Y%m%d_%H%M%S).tsv"
{
  echo -e "task\treward_mean\tn_errors\tinput_tokens\toutput_tokens\tcache_read_tokens\ttotal_tokens\tcost_usd\tverified_success_per_mtok\tjob_dir\tresult_json"
} > "${SUMMARY_TSV}"
echo "Writing reward summary to ${SUMMARY_TSV}"

while IFS= read -r task || [ -n "${task}" ]; do
  [ -z "${task}" ] && continue
  task_dir="${BENCH_DIR}/${task}"
  if [ ! -d "${task_dir}" ]; then
    echo "Skipping missing task: ${task_dir}" >&2
    continue
  fi
  echo "=== Running task: ${task} ==="
  KIMI_CLI_WHEEL_PATH="${KIMI_CLI_WHEEL_PATH}" \
    harbor run -p "${task_dir}" \
      --jobs-dir "${JOBS_DIR}" \
      --agent-import-path "${AGENT_IMPORT_PATH}" \
      -m "${MODEL}" \
      --n-concurrent 1

  latest_job_dir="$(ls -td "${JOBS_DIR}"/20* 2>/dev/null | head -n 1 || true)"
  if [ -z "${latest_job_dir}" ] || [ ! -f "${latest_job_dir}/result.json" ]; then
    echo "Warning: result.json not found for task ${task}" >&2
    continue
  fi

  python3 - "${task}" "${latest_job_dir}" "${SUMMARY_TSV}" <<'PY'
import json
import pathlib
import sys

task, job_dir, out_tsv = sys.argv[1:4]
job_path = pathlib.Path(job_dir)
result_path = job_path / "result.json"
data = json.loads(result_path.read_text(encoding="utf-8"))
evals = data.get("stats", {}).get("evals", {})
if evals:
    entry = next(iter(evals.values()))
    metrics = entry.get("metrics", [])
    reward_mean = metrics[0].get("mean") if metrics else None
    n_errors = entry.get("n_errors")
else:
    reward_mean = None
    n_errors = data.get("stats", {}).get("n_errors")


def _int_or_zero(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _collect_token_totals(root):
    """Sum llm_call entries from every agent token_ledger.jsonl in the trial dir."""
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    total_tokens = 0
    cost_usd = 0.0
    found = False
    for ledger_path in sorted(root.rglob("token_ledger.jsonl")):
        found = True
        try:
            lines = ledger_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            kind = entry.get("kind")
            if kind not in (None, "llm_call"):
                continue
            inp = (
                _int_or_zero(entry.get("input_other"))
                + _int_or_zero(entry.get("input_cache_read"))
                + _int_or_zero(entry.get("input_cache_creation"))
            )
            out = _int_or_zero(entry.get("output"))
            input_tokens += inp
            output_tokens += out
            cache_read_tokens += _int_or_zero(entry.get("input_cache_read"))
            total_tokens += inp + out
            cost_raw = entry.get("cost_usd", 0.0)
            if isinstance(cost_raw, (int, float)) and not isinstance(cost_raw, bool):
                cost_usd += float(cost_raw)
    if not found:
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
        "total_tokens": total_tokens,
        "cost_usd": round(cost_usd, 6),
    }


token_totals = _collect_token_totals(job_path)
if token_totals is not None:
    input_tokens = str(token_totals["input_tokens"])
    output_tokens = str(token_totals["output_tokens"])
    cache_read_tokens = str(token_totals["cache_read_tokens"])
    total_tokens = str(token_totals["total_tokens"])
    cost_usd = f"{token_totals['cost_usd']:.6f}"
else:
    input_tokens = ""
    output_tokens = ""
    cache_read_tokens = ""
    total_tokens = ""
    cost_usd = ""

reward_num = (
    reward_mean
    if isinstance(reward_mean, (int, float)) and not isinstance(reward_mean, bool)
    else None
)
if reward_num is not None and token_totals is not None and token_totals["total_tokens"] > 0:
    verified_success_per_mtok = f"{reward_num * 1_000_000.0 / token_totals['total_tokens']:.4f}"
else:
    verified_success_per_mtok = ""

with open(out_tsv, "a", encoding="utf-8") as f:
    f.write(
        f"{task}\t{reward_mean if reward_mean is not None else ''}\t"
        f"{n_errors if n_errors is not None else ''}\t"
        f"{input_tokens}\t{output_tokens}\t{cache_read_tokens}\t{total_tokens}\t"
        f"{cost_usd}\t{verified_success_per_mtok}\t{job_dir}\t{result_path}\n"
    )
print(
    f"Collected reward: task={task}, mean={reward_mean}, errors={n_errors}, "
    f"total_tokens={total_tokens or 'n/a'}, cost_usd={cost_usd or 'n/a'}, "
    f"verified_success_per_mtok={verified_success_per_mtok or 'n/a'}"
)
PY
done < "${TASK_FILE}"

echo
echo "=== Accuracy smoke reward summary ==="
cat "${SUMMARY_TSV}"
