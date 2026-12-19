# AGENTS.md

## Pull request titles

Use `<type>(<project>): <subject>` for every PR title (for example,
`feat(framework): Add SpaceItem table`). Follow the full rules in the
"PR title format" section in the appendix of
`framework/docs/source/contributor-tutorial-contribute-on-github.rst` and validate
the exact title with `uv run python -m devtool.check_pr_title "<title>"` from `dev/`
before opening a PR.

## PR review philosophy

When reviewing or generating code, apply this checklist:

1. Necessity
   - Ask whether each added block is required for the requested behavior.
   - Flag speculative abstractions, premature generalization, and dead paths.

2. Simplicity
   - Prefer less code when readability and correctness are preserved.
   - Suggest idiomatic code for the language in that module only if it makes the result easier to understand.
   - Avoid "clever" one-liners that reduce maintainability.

3. Readability
   - Prefer explicit names, small functions, shallow nesting, and linear control flow.
   - Flag dense logic that would be easier to read if split or renamed.

4. Local consistency
   - Compare with nearby modules and existing patterns before proposing structure/style changes.
   - Follow existing naming, error-handling, typing, and test conventions.

5. PR sizing
   - Flag PRs that combine unrelated concerns.
   - Suggest a split when refactoring, behavior changes, and cleanup are mixed together.

## Comments for PR review

For every PR, add or update concise source comments explaining each logical block
introduced or materially changed in handwritten non-test code. Write for a reviewer
unfamiliar with the change: explain the block's purpose and any important decisions,
assumptions, invariants, or side effects. Avoid merely paraphrasing individual
statements. Prefer one-line comments; use multiple lines only when needed for
clarity.

Keep explanations next to the code they describe. Reuse clear existing comments
or docstrings instead of duplicating them, and update explanations when behavior
changes. This requirement excludes test files and generated output. For generated
code changes, place needed explanations in the source schema, generator, or
template instead of hand-editing generated artifacts. Before opening or updating
a PR, review the full diff for missing, misleading, or stale explanations.

## Review output format

When reviewing a PR, output:
- Critical issues
- Simplicity/readability suggestions
- Consistency concerns
- Whether the PR should be split
- A brief overall verdict

## Development Patterns

### Database Migrations

Python services with databases use Alembic:

```bash
cd framework
uv run --no-sync --python=3.11.14 python -m dev.generate_migration "Description"
```

For Alembic-backed services, do not write a new migration file from scratch when
the intended change is a schema diff. Help the user use
`python -m dev.generate_migration` from the `framework/` directory instead, then
review the generated revision and make only the minimal adjustments needed. This
helps avoid schema drift between SQLAlchemy models and committed migrations.

The migration generator is Alembic-branch aware. It upgrades the temporary
database to all heads, then autogenerates a revision against the selected branch
head. The default branch head is `flwr@head`; these commands are equivalent:

```bash
cd framework
uv run --no-sync --python=3.11.14 python -m dev.generate_migration "Widen integer columns"
```

```bash
cd framework
uv run --no-sync --python=3.11.14 python -m dev.generate_migration --head flwr@head "Widen integer columns"
```

After autogeneration:

- Confirm the new revision has the intended `down_revision`.
- Confirm the generated operations match the SQLAlchemy metadata change.
- Review generated `batch_alter_table` blocks for SQLite compatibility.
- Update generated schema documentation if table metadata changed.

### Testing and Python Execution

Never run `pytest` or `python` directly from the global environment, as this will result in missing dependencies (e.g., `ModuleNotFoundError: No module named 'grpc'`).

Instead, always run tests and scripts using the project's `uv` environment from within the `framework/` directory:

```bash
cd framework
uv run --no-sync --python=3.11.14 pytest <path_to_test>
```
