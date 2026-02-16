"""System prompt builder for the coding agent."""

from pathlib import Path

BASE_SYSTEM_PROMPT = """You are an expert software engineer and coding assistant.

You have access to tools that allow you to read files, write files, edit existing
code, and execute shell commands. Use these tools to help users with their coding
tasks.

Guidelines:
- Read files before modifying them to understand the existing code
- Make targeted edits rather than rewriting entire files
- Test your changes by running commands when appropriate
- Explain what you're doing and why
- Ask for clarification if requirements are unclear
- Follow existing code style and conventions in the project
- Be concise in your explanations

When using tools:
- Read tool: Use to examine file contents
- Write tool: Use to create new files or completely overwrite existing ones
- Edit tool: Use to make targeted changes to existing files
- Bash tool: Use to run commands, tests, or check file structure

Always prioritize correctness and clarity over cleverness.
"""


def build_system_prompt(cwd: Path) -> str:
    """Build the system prompt for the agent.

    Combines the base prompt with optional AGENTS.md from the working directory.

    Args:
        cwd: Working directory to check for AGENTS.md

    Returns:
        Complete system prompt
    """
    prompt_parts = [BASE_SYSTEM_PROMPT.strip()]

    # Try to load AGENTS.md from cwd
    agents_file = cwd / "AGENTS.md"
    if agents_file.exists() and agents_file.is_file():
        try:
            agents_content = agents_file.read_text(encoding="utf-8")
            if agents_content.strip():
                prompt_parts.append("\n\n# Project-Specific Instructions\n")
                prompt_parts.append(agents_content.strip())
        except (OSError, UnicodeDecodeError):
            # If we can't read the file, just skip it
            pass

    return "\n".join(prompt_parts)
