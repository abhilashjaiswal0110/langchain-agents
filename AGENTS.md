# Global development guidelines for the LangChain monorepo

This document provides context to understand the LangChain Python project and assist with development.

## Project architecture and context

### Monorepo structure

This is a Python monorepo with multiple independently versioned packages that use `uv`.

```txt
langchain/
├── deployment/               # Enterprise Agents Platform (production-ready)
│   ├── app/                 # Main application code
│   │   ├── agents/          # Agent implementations
│   │   ├── deepagents/      # Deep Agents framework
│   │   │   ├── core/        # Core components (middleware, types)
│   │   │   ├── config/      # Agent configurations
│   │   │   ├── software_dev/ # Software Development Deep Agent
│   │   │   │   ├── tools/    # 54+ SDLC tools including bash execution
│   │   │   │   │   ├── bash_execution_tools.py  # Secure command execution
│   │   │   │   │   └── azure_integration.py     # Azure deployment tools
│   │   │   ├── recruitment_agent.py # Recruitment Deep Agent
│   │   │   └── it_operations_agent.py # IT Ops Deep Agent
│   │   ├── auth/            # Authentication
│   │   ├── chains/          # LangChain chains
│   │   ├── governance/      # Governance framework
│   │   ├── integrations/    # External integrations
│   │   ├── memory/          # Session and conversation memory
│   │   ├── static/          # Web UI files
│   │   └── server.py        # FastAPI server
│   ├── data/                # Data storage
│   ├── docs/                # Documentation
│   ├── infrastructure/      # Azure Bicep IaC
│   ├── tests/               # Test suite
│   ├── pyproject.toml       # Dependencies
│   ├── langgraph.json       # LangGraph Studio config
│   └── README.md            # Deployment guide
├── libs/
│   ├── core/                # `langchain-core` primitives and base abstractions
│   ├── langchain/           # `langchain-classic` (legacy, no new features)
│   ├── langchain_v1/        # Actively maintained `langchain` package
│   ├── partners/            # Third-party integrations
│   │   ├── openai/          # OpenAI models and embeddings
│   │   ├── anthropic/       # Anthropic (Claude) integration
│   │   ├── ollama/          # Local model support
│   │   └── ...              # Other integrations maintained by the LangChain team
│   ├── text-splitters/      # Document chunking utilities
│   ├── standard-tests/      # Shared test suite for integrations
│   └── model-profiles/      # Model configuration profiles
├── .github/                 # CI/CD workflows and templates
├── .vscode/                 # VSCode IDE standard settings and recommended extensions
└── README.md                # Information about LangChain
```

- **Deployment layer** (`deployment/`): Production-ready enterprise agents platform with 12 production agents, REST APIs, Web UI, and comprehensive documentation. See [deployment/README.md](deployment/README.md) for details.
- **Core layer** (`langchain-core`): Base abstractions, interfaces, and protocols. Users should not need to know about this layer directly.
- **Implementation layer** (`langchain`): Concrete implementations and high-level public utilities
- **Integration layer** (`partners/`): Third-party service integrations. Note that this monorepo is not exhaustive of all LangChain integrations; some are maintained in separate repos, such as `langchain-ai/langchain-google` and `langchain-ai/langchain-aws`. Usually these repos are cloned at the same level as this monorepo, so if needed, you can refer to their code directly by navigating to `../langchain-google/` from this monorepo.
- **Testing layer** (`standard-tests/`): Standardized integration tests for partner integrations

## Enterprise Agents Platform

The `deployment/` folder contains a production-ready enterprise agents platform built with LangChain and LangGraph. This is a separate application layer on top of the core LangChain libraries.

### Key Features

- **12 Production Agents**: Research, Content Generation, Data Analysis, Document Processing, Multilingual RAG, HITL IT Support, ServiceNow ITSM, Code Assistant, Document Intelligence, Employee Experience, Recruitment, Software Development
- **Deep Agents Framework**: Three advanced agents with planning, subagent delegation, and context management (IT Operations, Sales Intelligence, Recruitment)
- **IT Support Agents**: Four conversational agents with session memory (IT Helpdesk, ServiceNow, Document Intelligence, Employee Experience)
- **REST API**: FastAPI server with LangServe integration
- **Web UI**: Interactive chat interfaces for agent testing
- **LangGraph Studio**: Visual development and debugging interface
- **Security**: API key authentication, CORS, secrets management
- **Observability**: LangSmith tracing and evaluation framework
- **Docker Deployment**: Production-ready containerization

### Verified Agent Inventory (2026-05-09)

All agents below confirmed loaded and live-tested against Azure OpenAI (`o4-mini`):

| Category | Agent | API Path | Status |
|----------|-------|----------|--------|
| Enterprise | Research | `/api/enterprise/research/invoke` | ✅ Live |
| Enterprise | Content | `/api/enterprise/content/invoke` | ✅ Loaded |
| Enterprise | Data Analyst | `/api/enterprise/data-analyst/invoke` | ✅ Loaded |
| Enterprise | Document | `/api/enterprise/documents/invoke` | ✅ Loaded |
| Enterprise | Multilingual RAG | `/api/enterprise/rag/invoke` | ✅ Loaded |
| Enterprise | HITL Support | `/api/enterprise/support/invoke` | ✅ Loaded |
| Enterprise | Code Assistant | `/api/enterprise/code/invoke` | ✅ Loaded |
| Enterprise | Document Intelligence | `/api/enterprise/document-intelligence/invoke` | ✅ Loaded |
| Deep Agent | IT Operations | `/api/deepagent/start` + `/api/deepagent/chat` | ✅ Live |
| Deep Agent | Sales Intelligence | `/api/sales-agent/start` + `/api/sales-agent/chat` | ✅ Loaded |
| Deep Agent | Recruitment | `/api/recruitment-agent/start` + `/api/recruitment-agent/chat` | ✅ Loaded |
| IT Support | IT Helpdesk | `/api/conversation/start` (`it_helpdesk`) | ✅ Live |
| IT Support | ServiceNow | `/api/conversation/start` (`servicenow`) | ✅ Loaded |
| IT Support | Document Intelligence | `/api/conversation/start` (`document_intelligence`) | ✅ Loaded |
| IT Support | Employee Experience | `/api/conversation/start` (`employee_experience`) | ✅ Loaded |
| Software Dev | Software Dev Agent | `/api/software-dev-agent/start` | ✅ Loaded |

### Development Context

When working on enterprise agents in the `deployment/` folder, follow these additional guidelines:

**File Organization:**
- Agent implementations: `deployment/app/agents/` or `deployment/app/deepagents/`
- API routes: `deployment/app/server.py` or agent-specific `routes.py` files
- Tests: `deployment/tests/` (mirror source structure)
- Documentation: `deployment/docs/` and `deployment/KNOWLEDGE.md`

**Agent Development Patterns:**
- Inherit from `BaseAgent` for standard agents
- Use LangGraph StateGraph for workflow orchestration
- Implement streaming endpoints for real-time feedback
- Add comprehensive tests with pytest
- Update `deployment/KNOWLEDGE.md` with architecture details

**Testing Requirements:**
- Unit tests: No external dependencies
- Integration tests: Test with real LLM providers
- Evaluation tests: Use LangSmith datasets for agent performance
- All tests in `deployment/tests/` with clear naming

**Commit Scope for Deployment:**
Use `deployment` or specific agent scopes for enterprise agents work:
```txt
feat(deployment): add new enterprise agent
feat(software-dev-agent): add code generation tools
fix(recruitment-agent): resolve SharePoint authentication
docs(deployment): update architecture documentation
```

### Development tools & commands

- `uv` – Fast Python package installer and resolver (replaces pip/poetry)
- `make` – Task runner for common development commands. Each package under `libs/` has its own `Makefile`; feel free to look at it for available commands and usage patterns.
- `ruff` – Fast Python linter and formatter
- `mypy` – Static type checking
- `pytest` – Testing framework

This monorepo uses `uv` for dependency management. Local development uses editable installs declared under each package's `[tool.uv.sources]` table in `pyproject.toml`, so path dependencies resolve to your working tree instead of PyPI.

Each package in `libs/` has its own `pyproject.toml`, `uv.lock`, and `Makefile`. There is no workspace-level `pyproject.toml` or `Makefile` at the repo root — always `cd` into the package you are working on before running the commands below (for example `cd libs/langchain_v1` or `cd libs/core`).

Before running your tests, set up all packages by running:

```bash
# For all groups
uv sync --all-groups

# or, to install a specific group only:
uv sync --group test
```

```bash
# Run unit tests (no network)
make test

# Run specific test file
uv run --group test pytest tests/unit_tests/test_specific.py
```

```bash
# Lint code
make lint

# Format code
make format

# Type checking
uv run --group lint mypy .
```

#### Environment and dependency management

Use `uv` for all environment and dependency operations in this monorepo. Do not invoke `pip`, `poetry`, or `conda` directly.

- Let `uv` manage the interpreter and virtual environments — `uv sync` and `uv run` operate without manual `source .venv/bin/activate`. Do not create ad-hoc virtual environments outside the package directory.
- Each package targets its own supported Python range via its `pyproject.toml`; do not pin a global Python version. If you need an interpreter explicitly, defer to the package's `requires-python` rather than assuming system Python.
- Install dependencies explicitly through `uv sync` (optionally `--group <name>` / `--all-groups`); never let them install implicitly.
- Don't mix environments within a session, and don't add new dependencies unless strictly required — when you do, justify them (recent releases/commits, adoption).

#### Key config files

There is no single workspace config at the repository root. Configuration lives per package:

- `libs/<package>/pyproject.toml`: Package metadata and dependency groups (`test`, `lint`, `typing`, `dev`, …)
- `libs/<package>/uv.lock`: Locked dependencies for reproducible builds
- `libs/<package>/Makefile`: Development tasks for that package (`test`, `lint`, `format`, `type`, …)
- `libs/Makefile`: Cross-package `lock` / `check-lock` only
- `.pre-commit-config.yaml` (repo root): Git hooks that run per-package format/lint

#### PR and commit titles
Follow Conventional Commits. See `.github/workflows/pr_lint.yml` for allowed types and scopes. All titles must include a scope with no exceptions — even for the main `langchain` package.

- Start the text after `type(scope):` with a lowercase letter, unless the first word is a proper noun (e.g. `Azure`, `GitHub`, `OpenAI`) or a named entity (class, function, method, parameter, or variable name).
- Wrap named entities in backticks so they render as code. Proper nouns are left unadorned.
- Keep titles short and descriptive — save detail for the body.

Examples:

```txt
feat(langchain): add new chat completion feature
fix(core): resolve type hinting issue in vector store
chore(anthropic): update infrastructure dependencies
feat(langchain): `ls_agent_type` tag on `create_agent` calls
fix(openai): infer Azure chat profiles from model name
```

#### Branch naming

Branches should be prefixed `<github-username>/<scope>/<short-description>`:

- `<github-username>` — the author's GitHub login (e.g. `mdrxy`).
- `<scope>` — the same scope used in the Conventional Commit title (`core`, `langchain`, partner name, `infra`, `docs`, etc.).
- `<short-description>` — kebab-case, brief, no trailing slash.

Examples:

```txt
mdrxy/anthropic/normalize-tool-call-ids
mdrxy/core/vector-store-type-hints
mdrxy/infra/agents-md-branch
```

#### PR descriptions

The description *is* the summary — do not add a `# Summary` header.
- When the PR closes an issue, lead with the closing keyword on its own line at the very top, followed by a horizontal rule and then the body:

  ```txt
  Closes #123

  ---

  <rest of description>
  ```

  Only `Closes`, `Fixes`, and `Resolves` auto-close the referenced issue on merge. `Related:` or similar labels are informational and do not close anything.

- Explain the *why*: who benefits, what problem they had, and how this solves it. Prefer a simple user story over a long summary.
- Write for readers who may be unfamiliar with this area of the codebase. Avoid insider shorthand and prefer language that is friendly to public viewers — this aids interpretability.
- Do **not** cite line numbers; they go stale as soon as the file changes.
- Rarely include full file paths or filenames. Reference the affected symbol, class, or subsystem by name instead.
- Wrap class, function, method, parameter, and variable names in backticks.
- For net new features or behavior-changing bugfixes, PR descriptions should include a `## Release note` section that states the user-visible change in release-note-ready language.
- Skip dedicated "Test plan" or "Testing" sections in most cases. Mention tests only when coverage is non-obvious, risky, or otherwise notable.
- Call out areas of the change that require careful review.
- Add a brief disclaimer noting AI-agent involvement in the contribution.

## Core development principles

### Maintain stable public interfaces

CRITICAL: Always attempt to preserve function signatures, argument positions, and names for exported/public methods. Do not make breaking changes.
You should warn the developer for any function signature changes, regardless of whether they look breaking or not.

**Before making ANY changes to public APIs:**

- Check if the function/class is exported in `__init__.py`
- Look for existing usage patterns in tests and examples
- Use keyword-only arguments for new parameters: `*, new_param: str = "default"`
- Mark experimental features clearly with docstring warnings (using MkDocs Material admonitions, like `!!! warning`)

Ask: "Would this change break someone's code if they used it last week?" A stable signature does not guarantee stable behavior. Check shipped defaults, equality, `repr`, serialization, and persisted state for changes that callers can observe.

- Flag incompatible changes with `!` in the PR title (which applies the `breaking` label). Prefer adding the new behavior as opt-in and changing the default in a major release. Do not ship an incompatible default change in a minor release without explicit maintainer approval and a documented migration plan.
- Test any compatibility shim at the public behavior it preserves, including subclasses with different semantics. For example, ordinary message equality can ignore generated IDs while two `RemoveMessage` objects targeting different IDs must remain distinct.
- For an approved behavior change, include a concrete before/after example and migration steps in the release notes.

### Code quality standards

All Python code MUST include type hints and return types.

```python title="Example"
def filter_unknown_users(users: list[str], known_users: set[str]) -> list[str]:
    """Single line description of the function.

    Any additional context about the function can go here.

    Args:
        users: List of user identifiers to filter.
        known_users: Set of known/valid user identifiers.

    Returns:
        List of users that are not in the `known_users` set.
    """
```

- Use descriptive, self-explanatory variable names.
- Follow existing patterns in the codebase you're modifying
- Attempt to break up complex functions (>20 lines) into smaller, focused functions where it makes sense

### Testing requirements

Every new feature or bugfix MUST be covered by unit tests.

- Unit tests: `tests/unit_tests/` (no network calls allowed)
- Integration tests: `tests/integration_tests/` (network calls permitted)
- We use `pytest` as the testing framework; if in doubt, check other existing tests for examples.
- The testing file structure should mirror the source code structure.

**Checklist:**

- [ ] Tests fail when your new logic is broken
- [ ] Happy path is covered
- [ ] Edge cases and error conditions are tested
- [ ] Use fixtures/mocks for external dependencies
- [ ] Tests are deterministic (no flaky tests)
- [ ] Does the test suite fail if your new logic is broken?

### Security and risk assessment

- No `eval()`, `exec()`, or `pickle` on user-controlled input
- Proper exception handling (no bare `except:`) and use a `msg` variable for error messages
- Remove unreachable/commented code before committing
- Race conditions or resource leaks (file handles, sockets, threads).
- Ensure proper resource cleanup (file handles, connections)

### Documentation standards

Use Google-style docstrings with Args section for all public functions.

```python title="Example"
def send_email(to: str, msg: str, *, priority: str = "normal") -> bool:
    """Send an email to a recipient with specified priority.

    Any additional context about the function can go here.

    Args:
        to: The email address of the recipient.
        msg: The message body to send.
        priority: Email priority level.

    Returns:
        `True` if email was sent successfully, `False` otherwise.

    Raises:
        InvalidEmailError: If the email address format is invalid.
        SMTPConnectionError: If unable to connect to email server.
    """
```

- Types go in function signatures, NOT in docstrings
  - If a default is present, DO NOT repeat it in the docstring unless there is post-processing or it is set conditionally.
- Focus on "why" rather than "what" in descriptions
- Document all parameters, return values, and exceptions
- Keep descriptions concise but clear
- Ensure American English spelling (e.g., "behavior", not "behaviour")
- Do NOT use Sphinx-style double backtick formatting (` ``code`` `). Use single backticks (`` `code` ``) for inline code references in docstrings and comments.

#### Model references in docs and examples

Always use the latest generally available (GA) models when referencing LLMs in docstrings and illustrative code snippets. Avoid preview or beta identifiers unless the model has no GA equivalent. Outdated model names signal stale code and confuse users.

Before writing or updating model references, verify current model IDs against the provider's official docs. Do not rely on memorized or cached model names — they go stale quickly.

Changing **shipped default parameter values** in code (e.g., a `model=` kwarg default in a class constructor) may constitute a breaking change — see "Maintain stable public interfaces" above. This guidance applies to documentation and examples, not code defaults.

For model *profile data* (capability flags, context windows), use the `langchain-profiles` CLI described below.

## Software Development Deep Agent - Bash Execution & Azure Integration

### Overview

The Software Development Deep Agent now includes secure bash execution capabilities and Azure cloud integration for automated SDLC workflows.

### Bash Execution Tools

**Location**: `deployment/app/deepagents/software_dev/tools/bash_execution_tools.py`

**Key Features**:
- **Multi-platform support**: Bash (Linux/macOS), PowerShell (Windows), CMD fallback
- **Security validation**: Blocks dangerous commands (rm -rf /, fork bombs, dd to devices)
- **Warning system**: Flags risky operations (sudo, recursive deletes, curl | bash)
- **Cross-platform detection**: Automatic shell selection based on OS
- **Timeout protection**: Per-tool configurable timeout (30 s for command/code execution, 120 s for test runs, 300 s for dependency installs)

**Available Tools** (4 total):
| Tool | Purpose |
|------|---------|
| `execute_bash_command` | Execute shell commands with security validation |
| `execute_python_code` | Run Python code snippets in isolated environment |
| `execute_tests_real` | Run test suites (pytest, npm test, cargo test) |
| `install_dependencies` | Install package dependencies (pip, npm, cargo) |

**Security Patterns**:
```python
# Blocked dangerous commands
rm -rf /                    # Root directory deletion
:(){ :|:& };:              # Fork bomb
dd if=... of=/dev/...      # Writing to devices
mkfs.ext4 /dev/...         # Filesystem formatting

# Warned risky commands
rm -rf /tmp/mydir          # Recursive deletion
sudo apt-get install       # Elevated privileges
curl ... | bash            # Piping web content to shell
```

**Usage Example**:
```python
from app.deepagents.software_dev.tools.bash_execution_tools import (
    execute_bash_command,
    execute_python_code,
    execute_tests_real,
)

# Execute a bash command
result = execute_bash_command.invoke({
    "command": "pytest tests/",
    "timeout": 60,
    "working_directory": "/path/to/project"
})

# Run Python code
result = execute_python_code.invoke({
    "code": "print('Hello, World!')",
    "timeout": 10
})

# Run tests
result = execute_tests_real.invoke({
    "test_framework": "pytest",
    "test_path": "tests/unit/",
    "additional_args": "-v --cov"
})
```

### Azure Integration

**Location**: `deployment/app/deepagents/software_dev/tools/azure_integration.py`

**Purpose**: Enable Azure cloud-based execution for bash commands and deployments.

**Supported Azure Services**:
| Service | Purpose | Configuration |
|---------|---------|---------------|
| **Azure Container Instances (ACI)** | Ephemeral command execution | `ACI_CONTAINER_GROUP_NAME`, `ACI_CONTAINER_IMAGE` |
| **Azure Functions** | Serverless command execution | `AZURE_FUNCTIONS_APP_NAME`, `AZURE_FUNCTIONS_RUNTIME` |
| **Azure Kubernetes Service (AKS)** | Production-grade container orchestration | `AKS_CLUSTER_NAME`, `AKS_DEPLOYMENT_NAME` |
| **Azure App Service** | Web app deployment and execution | `AZURE_APP_SERVICE_NAME`, `AZURE_APP_SERVICE_PLAN` |
| **Azure Key Vault** | Secrets management for credentials | `AZURE_KEY_VAULT_NAME`, `AZURE_KEY_VAULT_URI` |

**Configuration**:
1. Copy `.azure.config.example` to `.azure.config`
2. Fill in your Azure subscription details:
```bash
# Azure subscription
AZURE_SUBSCRIPTION_ID=your-subscription-id
AZURE_RESOURCE_GROUP=rg-langchain-agents
AZURE_LOCATION=eastus

# Container Instances
ACI_CONTAINER_IMAGE=myregistry.azurecr.io/bash-executor:latest
ACI_CPU_CORES=1.0
ACI_MEMORY_GB=1.5

# Azure Functions
AZURE_FUNCTIONS_APP_NAME=func-langchain-bash-executor
AZURE_FUNCTIONS_RUNTIME=python
```

**Security Considerations**:
- `.azure.config` is excluded from version control via `.gitignore`
- Use Azure Key Vault for sensitive credentials
- Configure managed identities for passwordless authentication
- Implement RBAC policies for least-privilege access
- Enable Azure Monitor for audit logging

**Integration with Code Generation**:
The Code Generator subagent now has access to bash execution tools for:
- Running code formatters (black, prettier, gofmt)
- Executing linters (ruff, eslint, clippy)
- Verifying generated code through execution
- Installing dependencies automatically

**Testing**:
Comprehensive test suite available at `deployment/tests/test_bash_execution_tools.py`:
- Security validation tests (dangerous/risky command detection)
- Cross-platform shell detection
- Command execution with various scenarios
- Error handling and timeout protection
- Python code execution
- Test framework integration

**Best Practices**:
1. Always validate commands before execution
2. Use appropriate timeouts for long-running operations
3. Specify working directory for context-aware execution
4. Review security warnings before proceeding with risky commands
5. Use Azure Key Vault for production credentials
6. Monitor execution logs via LangSmith tracing

## Model profiles

Model profiles are generated using the `langchain-profiles` CLI in `libs/model-profiles`. The `--data-dir` must point to the directory containing `profile_augmentations.toml`, not the top-level package directory.

```bash
# Run from libs/model-profiles
cd libs/model-profiles

# Refresh profiles for a partner in this repo
uv run langchain-profiles refresh --provider openai --data-dir ../partners/openai/langchain_openai/data

# Refresh profiles for a partner in an external repo (requires echo y to confirm)
echo y | uv run langchain-profiles refresh --provider google --data-dir /path/to/langchain-google/libs/genai/langchain_google_genai/data
```

Example partners with profiles in this repo:

- `libs/partners/openai/langchain_openai/data/` (provider: `openai`)
- `libs/partners/anthropic/langchain_anthropic/data/` (provider: `anthropic`)
- `libs/partners/perplexity/langchain_perplexity/data/` (provider: `perplexity`)

The `echo y |` pipe is required when `--data-dir` is outside the `libs/model-profiles` working directory.

## CI/CD infrastructure

### Release process

Each partner package is released independently. The full flow is:

1. **Version bump PR.** Create a PR that bumps three files by one line each:
   - `langchain_<partner>/_version.py` — `__version__`
   - `pyproject.toml` — `version`
   - `uv.lock` — run `uv lock` from the package directory. If the diff includes unrelated changes (e.g. environment-dependent marker lines from a different local Python version), revert them and keep only the `version = "..."` line for the package being released

   Title follows Conventional Commits: `release(<partner>): <version>` (e.g. `release(openrouter): 0.2.6`). Use the branch name `release/<partner>-<version>`.

   Patch vs. minor bump follows in-repo precedent: within a `0.x` series, fixes and additive features get a patch bump (e.g. `session_id` field → 0.2.1→0.2.2, `parallel_tool_calls` → 0.2.3→0.2.4).

2. **Merge the PR** to `master`.

3. **Trigger the release workflow.** Run `gh workflow run` against the "🚀 Package Release" workflow (`_release.yml`, file ID `63880841`):

   ```bash
   gh workflow run 63880841 --repo langchain-ai/langchain \
     -f working-directory=<partner> -f release-version=<version>
   ```

   `working-directory` is the short partner name from the workflow's dropdown (e.g. `openrouter`, not `libs/partners/openrouter`).

4. **The workflow handles everything else automatically** — do **not** create a GitHub release or tag manually. The `mark-release` job (using `ncipollo/release-action`) creates the GitHub release, tag, and release notes after PyPI publish succeeds. The release notes body is auto-generated from commit history between the previous tag and HEAD.

   Monitor the run:

   ```bash
   gh run view <run-id> --repo langchain-ai/langchain
   ```

   The full job chain is: build → release-notes → pre-release-checks → TestPyPI publish → PyPI publish → tag GitHub release.

### Downstream compatibility checks

Before publishing a `langchain-core` or `langchain` release that changes observable behavior, test affected consumers against the exact built wheel. The [release workflow](.github/workflows/_release.yml) already checks the Deep Agents SDK and, for core, selected published partner packages. Supplement it with focused checks for affected consumers outside that matrix (for example, LangGraph for changes to message semantics). Record the wheel version, the checks and their results, and any gaps for the release owner before publishing. Use a release candidate when external validation is needed.

### PR labeling and linting

**Title linting** (`.github/workflows/pr_lint.yml`)

**Auto-labeling:**

- `.github/workflows/pr_labeler.yml` – Unified PR labeler (size, file, title, external/internal, contributor tier)
- `.github/workflows/pr_labeler_backfill.yml` – Manual backfill of PR labels on open PRs
- `.github/workflows/auto-label-by-package.yml` – Issue labeling by package
- `.github/workflows/tag-external-issues.yml` – Issue external/internal classification

### Integration test tracing (LangSmith)

Scheduled and manually dispatched integration tests (`integration_tests.yml`) trace every run to LangSmith so failures link back to the originating Actions run. (`_release.yml` runs integration tests too, but does not currently configure LangSmith tracing.)

**Env vars set by CI:**

- `LANGSMITH_API_KEY` — authenticates to LangSmith (repo secret, scoped to the "Scheduled testing" GitHub environment in `integration_tests.yml`).
- `LANGSMITH_TRACING: "true"` — enables tracing for the test process.
- `LANGSMITH_PROJECT` — the project traces are sent to. Defaults to `scheduled-testing-py` via a repo variable override: `${{ vars.LANGSMITH_PROJECT || 'scheduled-testing-py' }}`. To change the project, set the `LANGSMITH_PROJECT` repository variable in GitHub settings — do not hardcode it in the workflow.
- `LANGSMITH_TAGS` — comma-separated tags identifying the run: `github-actions`, the matrix working directory (e.g. `libs/partners/openai`), the Python version, and the commit SHA.
- `LANGSMITH_METADATA` — a JSON object built by the "Build LangSmith Metadata" step, containing `github_sha`, `github_run_id`, `github_run_attempt`, `github_run_url`, `github_workflow`, `github_event`, `github_ref`, `working_directory`, and `python_version`.

**The tracing bridge plugin:** The LangSmith SDK does not natively read `LANGSMITH_TAGS` or `LANGSMITH_METADATA` from the environment. The pytest plugin at `libs/standard-tests/langchain_tests/_langsmith_plugin.py` bridges that gap by entering `langsmith.run_helpers.tracing_context` for the duration of the test session. It only activates when `GITHUB_ACTIONS=true`, so local development is unaffected. Auto-discovered via the `pytest11` entry point in any package that depends on `langchain-tests`.

**Unit test isolation:** Unit tests must never make network calls or send traces. The `make test` target in the `libs/core` Makefile uses `env -u` to unset the tracing vars (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGCHAIN_PROJECT`) before running pytest. Additionally, `libs/core/tests/unit_tests/runnables/conftest.py` has a session-scoped autouse fixture that explicitly disables tracing for runnable unit tests, restoring the original environment afterward.

### Adding a new partner to CI

When adding a new partner package, update these files:

- `.github/ISSUE_TEMPLATE/*.yml` – Add to package dropdown
- `.github/dependabot.yml` – Add dependency update entry
- `.github/scripts/pr-labeler-config.json` – Add file rule and scope-to-label mapping
- `.github/workflows/_release.yml` – Add API key secrets if needed
- `.github/workflows/auto-label-by-package.yml` – Add package label
- `.github/workflows/check_diffs.yml` – Add to change detection
- `.github/workflows/integration_tests.yml` – Add integration test config
- `.github/workflows/pr_lint.yml` – Add to allowed scopes

## GitHub Actions & Workflows

This repository requires actions to be pinned to a full-length commit SHA. Attempting to use a tag will fail. Use the `gh` cli to query. Verify tags are not annotated tag objects (which would need dereferencing).

## Additional resources

- **LangChain Documentation:** https://docs.langchain.com/oss/python/langchain/overview and source at https://github.com/langchain-ai/docs or `../docs/`. Prefer the local install and use file search tools for best results. If needed, use the docs MCP server as defined in `.mcp.json` for programmatic access.
- **Contributing Guide:** [Contributing Guide](https://docs.langchain.com/oss/python/contributing/overview)
- **Enterprise Agents Platform:**
  - [Deployment Guide](deployment/README.md) – Quick start and feature overview
  - [Knowledge Base](deployment/KNOWLEDGE.md) – Comprehensive technical documentation
  - [Architecture Blueprint](deployment/docs/Project_Architecture_Blueprint.md) – System design and patterns
  - [API Reference](deployment/docs/api/README.md) – Complete endpoint documentation
  - [LangGraph Setup](deployment/LANGGRAPH_SETUP.md) – Visual development with LangGraph Studio
