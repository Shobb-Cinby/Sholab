# Connecting Cherry Studio (Desktop) to Colab Model Studio

## 1. OpenAI-Compatible Provider (Chat, Vision, Tool Calling)

1. In Colab Model Studio (**Settings -> Keys**), create a scoped API key restricted to your online LLM model(s).
2. In Cherry Studio, add an **OpenAI Compatible** provider:
   - **API Host**: `https://studio.example.com/v1` (or pinned `/instances/<runtime_id>/v1`)
   - **API Key**: `sk-colab-...`
   - **Model ID**: click Fetch Models or enter your active model ID
3. Recommended settings for single-slot (`--parallel 1`) GPUs:
   - Disable automatic conversation-title generation on the same model (or assign a lightweight model) so background requests do not queue behind main chat replies.
   - Enable Cherry Studio's built-in **Web Search** (Tavily / Bocha / Brave / SearXNG) and **MCP Servers** for full internet search + tool execution.

## 2. Optional MCP Connection (Image / Video / TTS / Workflows)

Add `colab-studio-mcp` in Cherry Studio's MCP settings using `--mode inference` and your scoped `COLAB_STUDIO_API_KEY`.
