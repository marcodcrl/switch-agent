"""Text cleanup applied to raw model output.

Kept free of any dependency -- llama.cpp, config, agents -- so both the LLM
wrapper and the prompt parsers can use it.
"""
import re

# Reasoning-channel markers. Models that think out loud emit the thought
# first and the answer after the last marker; llama.cpp returns the whole
# completion, so without this the markers and the thinking reach the caller
# verbatim: into answers shown to users, into saved transcripts, and into
# whatever parses the reply.
CHANNEL_RE = re.compile(r"<\|?/?(?:channel|thought|analysis|message|final)\|?>?", re.I)


def strip_reasoning(text: str) -> str:
    """Return the answer, dropping any reasoning channel in front of it.

    Everything up to and including the LAST marker is the model thinking;
    what follows is the reply. If that leaves nothing the whole text was
    reasoning, so it is kept with the markers removed rather than handing
    back an empty string.
    """
    text = text or ""
    markers = list(CHANNEL_RE.finditer(text))
    if not markers:
        return text.strip()
    tail = text[markers[-1].end():].strip()
    return tail or CHANNEL_RE.sub("", text).strip()
