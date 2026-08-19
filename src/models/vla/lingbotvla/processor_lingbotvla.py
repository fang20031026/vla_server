from __future__ import annotations


class LingbotVlaProcessor:
    """Placeholder for the external LingbotVLA processor implementation."""

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise NotImplementedError(
            "LingbotVLA checkpoints require the original LingbotVLA processor "
            "implementation. Vendor it into src/models/vla/lingbotvla/ before "
            "running inference."
        )
