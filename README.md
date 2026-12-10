# dsh-agent-cli

A command-line research agent with multi-backend web search and content extraction.

## Features

- Multiple search backends: Baidu, Bing, DuckDuckGo, Serper, Tavily
- Web page fetching and content extraction
- Result merging and reranking
- Interactive REPL powered by Claude

## Setup

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Create a `.env` file with your configuration:

   ```
   ANTHROPIC_BASE_URL=https://api.anthropic.com
   ANTHROPIC_AUTH_TOKEN=your_token_here
   ANTHROPIC_MODEL=claude-sonnet-4-6
   ```

3. Run the agent:

   ```bash
   python -m src.cli.main
   ```

## Project structure

- `src/agent/` - LLM client and agent loop
- `src/backends/` - Search backend implementations
- `src/cli/` - Command-line interface and REPL
- `src/fetch/` - Page fetching and extraction
- `src/fusion/` - Result merging and reranking
- `src/tools/` - Tool definitions and registry

## Note

`.env` is gitignored. Never commit your API token.
