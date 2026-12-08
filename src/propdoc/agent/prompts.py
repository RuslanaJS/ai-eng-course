"""What the model is told: the system prompt and the tool specs, both loaded from prompts/.

    prompts/agent_system_vN.md   the system prompt ({today} is replaced by the date)
    prompts/agent_tools_vN.json  for each tool: when to call it, and a description of each parameter

A tool spec for the API is {name, description, input_schema}: the input_schema (types, limits) is
generated from the Pydantic argument model in tools.py, and the descriptions are taken from the
JSON file. So the checks live in code and the wording lives in a versioned prompt file.

Who uses it: agent/cli.py loads both once per run and passes them to agent_loop.run_agent().
"""

import json
from datetime import date

from ..extraction.prompts import load_prompt
from ..ingest.fetch import ROOT
from .tools import ARGS

SYSTEM = "agent_system_v7"
TOOLS = "agent_tools_v5"


def load_tool_specs(version=TOOLS, names=None):
    """Tool specs for the API from prompts/<version>.json and tools.ARGS, for the tools in `names`
    (all by default). Raises ValueError if a tool or a parameter has no description, so a new
    parameter cannot reach the model undescribed."""
    path = ROOT / "prompts" / f"{version}.json"
    descriptions = json.loads(path.read_text(encoding="utf-8"))
    specs = []
    for name in names or [n for n in ARGS if n in descriptions]:
        if name not in descriptions:
            raise ValueError(f"{path.name}: no description for tool {name}")
        schema = ARGS[name].model_json_schema()
        schema.pop("title", None)
        for param, prop in schema.get("properties", {}).items():
            prop.pop("title", None)
            if param not in descriptions[name]["params"]:
                raise ValueError(f"{path.name}: no description for {name}.{param}")
            prop["description"] = descriptions[name]["params"][param]
        specs.append({"name": name, "description": descriptions[name]["description"], "input_schema": schema})
    return specs


def system_prompt(version=SYSTEM, today=None):
    """The system prompt prompts/<version>.md with today's date put in (tests pass a fixed date)."""
    return load_prompt(version).replace("{today}", today or date.today().isoformat())
