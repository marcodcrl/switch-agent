"""The shared shape every tool the planner can call must have.

Using a Protocol (structural typing) rather than a base class means a tool
just needs to match this shape -- no inheritance required -- which keeps
RAGTool/PandasTool in planner.py as thin, independent wrappers.
"""
from typing import Any, Dict, List, Optional, Protocol


class Tool(Protocol):
    name: str
    description: str

    def run(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run the tool for one question turn.

        Must return a dict with at least {"answer": str, "success": bool}.
        May include tool-specific extras (e.g. "sources", "prompt", "code").
        """
        ...
