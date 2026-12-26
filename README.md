# agent-verify-loop

[![CI](https://github.com/Liooo0/agent-verify-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/Liooo0/agent-verify-loop/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-brightgreen.svg)](#)

**Isolation-first, unattended local coding-agent verification loop controller — runs agents in clean isolated clones, kills runaway subprocess trees by process group, caps stdout/stderr in memory, and exports auditable patches without ever touching your live working tree. Zero external dependencies.**

隔离优先、可无人值守的本地多 Agent 验证闭环控制器（v5，纯 Python 标准库、零依赖）：让编码 Agent 在独立隔离克隆中反复执行「修改 → 跑验证命令 → 失败归因重试」，全程**绝不触碰原仓库工作区**，通过进程组击杀与有界流读取根治无人值守场景下的死锁与 OOM，最终只导出可审查的完整补丁。

## Why This Exists (Battle-Tested P0/P1 Fixes)

Built from real unattended overnight runs where naive agent loops failed catastrophically:

| Failure Mode in Naive Loops | How `verify_loop.py` (v5) Solves It |
| :--- | :--- |
| **Orphaned grandchild processes hang forever** (`timeout=2s` blocked 132s in real test) | Runs every command in a dedicated session (`start_new_session=True`), kills the entire process group via `os.killpg` (`SIGTERM` → grace → `SIGKILL`) |
| **Runaway stdout triggers OOM** (real test accumulated 6.36 GB in memory) | Dual-thread bounded pipe draining (`MAX_CAPTURE_BYTES = 4 MiB/stream`) drains pipes continuously without buffering unbounded bytes |
| **Agent `git checkout --` destroys uncommitted work** | Read-only toward the source repo; executes all agent edits inside an isolated clone with pre-clone size gate (`--max-clone-mb`) |
| **Agent `git add -A` pollutes commit history** | Never commits to your source repo; exports clean patches & manifests for human review |
| **Duplicate controllers race on the same task** | Non-blocking exclusive `fcntl.flock` job lock + optional [`teamq`](https://github.com/Liooo0/teamq) claim/heartbeat/done integration |
| **Local GPU contention during verification** | Coordinates via `flock` on optional [`comfy-gpuq`](https://github.com/Liooo0/comfy-gpuq) worker lock |

## Architecture

```
Source Repo (read-only)
        │  size check + isolated clone
        ▼
┌────────────────────────────────────────────────────────┐
│ Isolated Sandbox Clone                                 │
│  ┌──────────────┐     ┌──────────────────────────────┐ │
│  │ Coding Agent │ ──► │ Verify Command (process grp, │ │
│  │ (headless)   │ ◄── │ 4MB bounded pipes, timeout)  │ │
│  └──────────────┘     └──────────────┬───────────────┘ │
│     retry on failure                 │ pass            │
└──────────────────────────────────────┼─────────────────┘
                                       ▼
                     Exported Patch + JSONL Event Log
                     (zero mutations to source working tree)
```

## Quick Start

```bash
git clone https://github.com/Liooo0/agent-verify-loop.git
cd agent-verify-loop

# Run verification loop against a target repo and spec
python3 verify_loop.py \
  --workdir /path/to/your-repo \
  --spec docs/SPEC.md \
  --verify-cmd "pytest -q" \
  --max-ds-retries 2
```

### Key Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `VERIFY_LOOP_DSH_BIN` | Primary headless coding agent executable (default: `dsh`) |
| `VERIFY_LOOP_AGY_BIN` | Optional escalation agent (empty/disabled by default — never auto-escalates without explicit opt-in) |
| `VERIFY_LOOP_JOBS_ROOT` | Output directory for isolated runs, patches, and JSONL event logs |
| `VERIFY_LOOP_TEAMQ` | Optional path to `teamq.py` for shared task-board coordination |
| `VERIFY_LOOP_GPUQ_LOCK` | Optional GPU worker lockfile path for exclusive GPU coordination |
| `VERIFY_LOOP_FEISHU_WEBHOOK` | Optional webhook notification on completion/pause (disabled by default) |

## Testing

```bash
python3 -m unittest discover -s tests -v
```

Includes real regression tests that spawn hanging grandchild processes and emit >6 MiB of stdout to verify process-group termination and bounded memory capture.

## License

[MIT](LICENSE)
